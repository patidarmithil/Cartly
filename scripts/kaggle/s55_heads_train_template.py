"""Step 5.5: train one-pass Laya heads on the fine-tuned ml-base encoder. Private Kaggle GPU script, one T4.

The model (backend/app/understand/laya_heads.py, pasted below) encodes the state once and answers every question of
the pack with its own attention pooling and linear layer. The encoder starts from our step 5.4 ml-base checkpoint
(private dataset cartly-laya-mlbase, loaded with laya.train.load_checkpoint); the heads start fresh.

- loss: cross-entropy per labelled question, averaged over the labelled decisions in the batch;
- AdamW, encoder lr ENC_LR, heads lr HEAD_LR, linear warm-up over 10% of the updates then cosine to zero, weight
  decay 0.01, clip 1.0, fp16 autocast, batch BATCH rows;
- after every epoch: scored on dev and dev_unseen; the best epoch by dev intent accuracy (ties: mean accuracy over the
  choice questions, eval/laya_metrics.py `selection_key`), never G1, is saved to <RUN>/best/;
- stops cleanly when TRAIN_BUDGET_S runs out, keeping the best finished epoch;
- at the end, fp32 raw logits of the best epoch for calib, dev and dev_unseen go to preds_<split>.jsonl
  (laya_metrics records, every labelled question of the row), for scoring and calibration on the laptop.

Input: datasets cartly-laya-data (train, calib, dev, dev_unseen; never G1) and cartly-laya-mlbase.
Output in /kaggle/working/<RUN>/: log.jsonl, best/ (encoder/, tokenizer/, heads.safetensors, heads_config.json),
preds_*.jsonl, summary.json.
"""
import os, sys, json, time, glob, math, random, subprocess, copy

CFG = json.loads('__CFG__')
RUN = "__RUN__"
OUT = os.path.join("/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("heads_out"), RUN)
T0 = time.time()
BUDGET_S = float(os.environ.get("TRAIN_BUDGET_S", CFG["budget_s"]))
EPOCHS = int(os.environ.get("EPOCHS", CFG["epochs"]))
TRAIN_LIMIT = int(os.environ.get("TRAIN_LIMIT", CFG["train_limit"]))
BATCH, EVAL_BATCH = CFG.get("batch", 32), 64
ENC_LR, HEAD_LR = CFG.get("enc_lr", 3e-5), CFG.get("head_lr", 1e-3)
SEED = 52

# ---- backend/app/understand/questions.py (pasted by the build script) ----
__QUESTIONS__
# ---- eval/laya_metrics.py ----
__METRICS__
# ---- backend/app/understand/laya_heads.py ----
__HEADS__
# ---- end of pasted files ----


def say(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def find(pattern):
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True) + glob.glob(f"**/{pattern}", recursive=True)
    if not hits:
        sys.exit(f"{pattern} not found")
    return hits[0]


def read_rows(name, limit=0):
    with open(find(f"{name}.jsonl"), encoding="utf-8") as fh:
        rows = [json.loads(l) for l in fh if l.strip()]
    return rows[:limit] if limit else rows


def examples(tok, rows, spec):
    """(ids, labels per spec position or -1, row) for every row."""
    out = []
    for r in rows:
        y = [label_index(s, r["expected"][s[0]]) if s[0] in r["expected"] else -1 for s in spec]
        out.append((encode(tok, r["state"]), y, r))
    return out


def run_batches(model, exs, device, amp):
    import torch
    model.eval()
    res = []
    with torch.no_grad():
        for s in range(0, len(exs), EVAL_BATCH):
            chunk = exs[s:s + EVAL_BATCH]
            ids, att = collate([e[0] for e in chunk], PAD)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                z = model(ids.to(device), att.to(device)).float().cpu().numpy()
            res.extend(zip(z, chunk))
    return res


def records(model, exs, spec, device, amp):
    """laya_metrics records: every labelled question of every row."""
    recs = []
    for z, (_ids, y, r) in run_batches(model, exs, device, amp):
        parts = split(z, spec)
        for (qid, t, opts), yi in zip(spec, y):
            if yi >= 0:
                recs.append({"id": r["id"], "qid": qid, "t": t, "opts": opts, "y": yi,
                             "z": [round(v, 5) for v in parts[qid]], "lang": r.get("lang")})
    return recs


def main():
    import torch
    import torch.nn.functional as F
    from laya.train import load_checkpoint
    global PAD
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    base_dir = os.path.dirname(find("rl_agent_config.json"))
    laya_model, tok, lcfg = load_checkpoint(base_dir)
    PAD = tok.pad_token_id
    spec = make_spec(QUESTIONS)
    model = HeadsModel(laya_model.encoder, spec).to(device)
    del laya_model
    train = examples(tok, read_rows("train", TRAIN_LIMIT), spec)
    evals = {s: examples(tok, read_rows(s), spec) for s in ("dev", "dev_unseen")}
    os.makedirs(OUT, exist_ok=True)
    lens = sorted(len(e[0]) for e in train)
    say(f"base {base_dir} ({lcfg.get('run')}, epoch {lcfg.get('epoch')}); train rows {len(train)}, tokens median "
        f"{lens[len(lens) // 2]} max {lens[-1]}; dev {len(evals['dev'])}, dev_unseen {len(evals['dev_unseen'])}; "
        f"spec {[(q, len(o)) for q, _t, o in spec]}")

    model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    groups = [{"params": [p for n, p in model.named_parameters() if n.startswith("encoder.")], "lr": ENC_LR},
              {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")], "lr": HEAD_LR}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train) / BATCH)
    total, warm = steps_per_epoch * EPOCHS, max(1, int(0.1 * steps_per_epoch * EPOCHS))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    torch.manual_seed(SEED)
    offsets, o = [], 0
    for _q, _t, opts in spec:
        offsets.append((o, o + len(opts)))
        o += len(opts)
    best_key, best_epoch, best_state, epoch_secs = (-1, -1), None, None, 0.0

    for epoch in range(EPOCHS):
        if (time.time() - T0) + 1.25 * epoch_secs > BUDGET_S:
            say(f"budget: not starting epoch {epoch + 1}")
            break
        t_ep = time.time()
        order = list(train)
        random.Random(SEED + epoch).shuffle(order)
        model.train()
        tot, n = 0.0, 0
        for s in range(0, len(order), BATCH):
            chunk = order[s:s + BATCH]
            ids, att = collate([e[0] for e in chunk], PAD)
            y = torch.tensor([e[1] for e in chunk], device=device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                z = model(ids.to(device), att.to(device))
            z = z.float()
            loss, count = 0.0, 0
            for i, (a, b) in enumerate(offsets):
                m = y[:, i] >= 0
                if m.any():
                    loss = loss + F.cross_entropy(z[m, a:b], y[m, i], reduction="sum")
                    count += int(m.sum())
            loss = loss / max(count, 1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
            n += 1
            if n % 25 == 0:
                say(f"epoch {epoch + 1}/{EPOCHS} step {n}/{steps_per_epoch} loss {loss.item():.4f}")
        entry = {"epoch": epoch + 1, "loss": round(tot / max(n, 1), 4), "train_secs": round(time.time() - t_ep)}
        keys = {}
        for sp, exs in evals.items():
            entry[sp] = score_all(records(model, exs, spec, device, amp))["per_question"]
            keys[sp] = selection_key(entry[sp])
        entry["dev_key"] = keys["dev"]
        if keys["dev"] > best_key:
            best_key, best_epoch = keys["dev"], epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            entry["best"] = True
        with open(os.path.join(OUT, "log.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        say(f"epoch {epoch + 1} loss {entry['loss']} dev intent {entry['dev']['intent']['accuracy']} dev_unseen intent "
            f"{entry['dev_unseen']['intent']['accuracy']} ({entry['train_secs']} s){' [best]' if entry.get('best') else ''}")
        epoch_secs = time.time() - t_ep

    if best_state is None:
        sys.exit("no epoch finished; nothing to write")
    model.load_state_dict(best_state)
    model.float()
    save(model, tok, os.path.join(OUT, "best"), {"run": RUN, "epoch": best_epoch, "base": "ml-base (step 5.4)",
                                               "enc_lr": ENC_LR, "head_lr": HEAD_LR, "batch": BATCH,
                                               "train_rows": len(train), "temperatures": None})
    # reload the saved files (fp16 encoder, the copy the laptop gets) and write fp32 logits
    model, tok, _ = load(os.path.join(OUT, "best"))
    model.to(device)
    summary = {"run": RUN, "best_epoch": best_epoch, "hours": None, "preds": {}}
    for sp in ("calib", "dev", "dev_unseen"):
        recs = records(model, examples(tok, read_rows(sp), spec), spec, device, False)
        with open(os.path.join(OUT, f"preds_{sp}.jsonl"), "w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")
        sc = score_all(recs)["per_question"]
        summary["preds"][sp] = sc
        say(f"{sp} fp32: " + "  ".join(f"{q} {v['accuracy']}" for q, v in sc.items()))
    summary["hours"] = round((time.time() - T0) / 3600, 3)
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    say("done", json.dumps({"best_epoch": best_epoch, "hours": summary["hours"]}))


PAD = 0

if __name__ == "__main__":
    if os.path.isdir("/kaggle"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "laya==0.4.10"], check=False)
        import importlib
        importlib.invalidate_caches()
    main()
