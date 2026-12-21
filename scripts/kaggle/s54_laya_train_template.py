"""Step 5.4: fine-tune one Laya checkpoint on the Cartly decision data. Private Kaggle GPU script, T4 x2.

The package's own `laya.train.finetune` is one device, scores nothing between epochs and keeps only the last
checkpoint. This script reuses its pieces (`load_checkpoint`, `to_internal`, `target_from_expected`, `make_item`,
`encode_item`, `rlcd_loss`, `sigma_at`, `save_checkpoint`) and adds what the step needs:

- data parallel over both GPUs (one process per GPU, gradients summed by hand before the optimizer step, so the
  GradScaler sees the same infinities on both ranks), with the notebook's settings: effective batch 64 (8 x 4 x 2),
  encoder lr 2.5e-5, head lr 1e-4, cosine to 1e-6, RLCD loss, fp16 autocast, gradient checkpointing;
- after every epoch, scored on dev and dev_unseen (fp16 autocast, for choosing the epoch);
- the epoch is chosen by dev intent accuracy, ties by mean accuracy over the choice questions, never by G1;
- stops cleanly when TRAIN_BUDGET_S runs out, keeping the best finished epoch;
- the best epoch is saved to <run>/best/ (the layout `laya.load` reads) with temperature 1.0, so probabilities from
  the checkpoint are softmax of the raw logits; step 5.5 fits the real temperatures on the laptop;
- then the saved checkpoint is reloaded and raw logits for calib, dev and dev_unseen are written to
  preds_<split>.jsonl in fp32, the precision the laptop runs.

Input: the private dataset cartly-laya-data (train, calib, dev, dev_unseen as jsonl). G1 is not in it.
Output in /kaggle/working/<RUN>/: log.jsonl (one line per epoch), best/, preds_*.jsonl, summary.json.

The build script fills in the run name and the config below and pastes eval/laya_metrics.py where marked.
"""
import os, sys, io, json, time, glob, math, random, subprocess

CFG = json.loads('__CFG__')
RUN = "__RUN__"
OUT = os.path.join("/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("laya_out"), RUN)
T0 = time.time()
BUDGET_S = float(os.environ.get("TRAIN_BUDGET_S", CFG["budget_s"]))
EPOCHS = int(os.environ.get("EPOCHS", CFG["epochs"]))
TRAIN_LIMIT = int(os.environ.get("TRAIN_LIMIT", CFG["train_limit"]))
MICRO_BATCH = 8
EFFECTIVE_BATCH = 64
EVAL_BATCH = 24

# ---- eval/laya_metrics.py (pasted by the build script) ----
__METRICS__
# ---- end of eval/laya_metrics.py ----


def say(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def read_rows(name, limit=0):
    hits = glob.glob(f"/kaggle/input/**/{name}.jsonl", recursive=True) + glob.glob(f"{name}.jsonl")
    if not hits:
        sys.exit(f"{name}.jsonl not found")
    with open(hits[0], encoding="utf-8") as fh:
        rows = [json.loads(l) for l in fh if l.strip()]
    return rows[:limit] if limit else rows


def build_items(tok, rows, max_len, head_max_len):
    """Like laya.train.items_from_rows, but every item remembers its question, row, language and true option."""
    from laya.train import to_internal, target_from_expected, encode_state, make_item
    items, skipped = [], 0
    for row in rows:
        state_ids = encode_state(tok, row["state"], max_len)
        for qid, question in row["questions"].items():
            if qid not in row["expected"]:
                continue
            q = to_internal(qid, question)
            target = target_from_expected(q, row["expected"][qid])
            item, reason = make_item(tok, q, target, state_ids, head_max_len, max_len)
            if reason:
                skipped += 1
                continue
            crit = q["crit"]
            opts = ["false", "true"] if q["t"] == "noul" else (list(map(str, crit.keys())) if isinstance(crit, dict)
                                                                else [str(i) for i in range(len(crit))])
            item.update(qid=qid, rid=row["id"], lang=row.get("lang"), t=q["t"], opts=opts,
                        y=max(range(len(target)), key=lambda i: target[i]))
            items.append(item)
    return items, skipped


def predict_records(model, tok, items, device, max_len, head_max_len, amp, parallel):
    """Raw logits per item, options in canonical order, as laya_metrics records."""
    import torch
    from laya.common import collate_items
    from laya.train import encode_item, _forward
    model.eval()
    recs = []
    with torch.no_grad():
        for s in range(0, len(items), EVAL_BATCH):
            chunk = items[s:s + EVAL_BATCH]
            batch = collate_items([[encode_item(tok, it, max_len, head_max_len, parallel=parallel) for it in chunk]],
                                  tok.pad_token_id)
            logits = _forward(model, batch, device, amp, False).cpu().numpy()
            for row, it in zip(logits, chunk):
                recs.append({"id": it["rid"], "qid": it["qid"], "t": it["t"], "opts": it["opts"], "y": it["y"],
                             "z": [round(float(v), 5) for v in row[:it["k"]]], "lang": it["lang"]})
    return recs


def worker(rank, world, base_dir):
    import torch
    import torch.distributed as dist
    from laya.common import collate_items, uses_parallel_layout
    from laya.train import (load_checkpoint, save_checkpoint, encode_item, rlcd_loss, sigma_at, optimizer_updates,
                            TrainConfig, _forward)

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    if world > 1:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29571")
        dist.init_process_group("nccl", rank=rank, world_size=world)
    main = rank == 0
    model, tok, cfg = load_checkpoint(base_dir)
    max_len, head_max_len = cfg.get("max_len", 512), cfg.get("head_max_len", 192)
    parallel = uses_parallel_layout(cfg)
    tc = TrainConfig(epochs=EPOCHS, micro_batch=MICRO_BATCH, grad_accum=EFFECTIVE_BATCH // (MICRO_BATCH * world))
    train_items, sk = build_items(tok, read_rows("train", TRAIN_LIMIT), max_len, head_max_len)
    evals = {s: build_items(tok, read_rows(s), max_len, head_max_len)[0] for s in ("dev", "dev_unseen")}
    if main:
        os.makedirs(OUT, exist_ok=True)
        say(f"base {CFG['base']} max_len {max_len} head {head_max_len}; train items {len(train_items)} (skipped {sk}), "
            f"dev {len(evals['dev'])}, dev_unseen {len(evals['dev_unseen'])}; world {world}, grad_accum {tc.grad_accum}")

    model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.head_checkpointing = True
    model.to(device).train()
    groups = [
        {"params": [p for n, p in model.named_parameters() if n.startswith("encoder.")], "lr": tc.encoder_lr},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")], "lr": tc.head_lr}]
    opt = torch.optim.AdamW(groups, weight_decay=tc.weight_decay)
    params = [p for g in groups for p in g["params"]]
    shard_n = len(train_items) // world
    per_rank_steps = math.ceil(shard_n / tc.micro_batch)
    updates_per_epoch = math.ceil(per_rank_steps / tc.grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=updates_per_epoch * EPOCHS, eta_min=tc.min_lr)
    scaler = torch.amp.GradScaler("cuda")
    torch.manual_seed(tc.seed + rank)
    log, best_key, best_epoch, epoch_secs = [], (-1, -1), None, 0.0

    def allreduce_grads():
        if world == 1:
            return
        flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])
        dist.all_reduce(flat)
        flat /= world
        o = 0
        for p in params:
            n = p.numel()
            p.grad = flat[o:o + n].view_as(p)
            o += n

    for epoch in range(EPOCHS):
        t_ep = time.time()
        # every rank decides alone, from the same clock; a rank that disagrees would hang the all-reduce, so rank 0 decides
        go = torch.tensor([1.0 if (time.time() - T0) + 1.25 * epoch_secs < BUDGET_S else 0.0], device=device)
        if world > 1:
            dist.broadcast(go, 0)
        if go.item() == 0:
            if main:
                say(f"budget: not starting epoch {epoch + 1} (epoch took {epoch_secs / 60:.1f} min)")
            break
        order = list(train_items)
        random.Random(tc.seed + epoch).shuffle(order)
        mine = order[rank::world][:shard_n]
        sigma = sigma_at(epoch, EPOCHS, tc.sigma_start, tc.sigma_end)
        model.train()
        opt.zero_grad(set_to_none=True)
        total, n_steps = 0.0, 0
        for start in range(0, len(mine), tc.micro_batch):
            chunk = [encode_item(tok, it, max_len, head_max_len, None, parallel) for it in mine[start:start + tc.micro_batch]]
            batch = collate_items([chunk], tok.pad_token_id)
            logits = _forward(model, batch, device, True, False)
            mask, target = batch["marker_mask"].to(device), batch["target"].to(device)
            loss = rlcd_loss(logits, target, mask, batch["qtype"].to(device), sigma, tc.rl_samples, tc.w_sph, tc.w_rps)
            window_start = (n_steps // tc.grad_accum) * tc.grad_accum
            window = min(tc.grad_accum, per_rank_steps - window_start)
            scaler.scale(loss / window).backward()
            n_steps += 1
            total += loss.item()
            if n_steps % tc.grad_accum == 0 or start + tc.micro_batch >= len(mine):
                allreduce_grads()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, tc.grad_clip)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
            if main and n_steps % 25 == 0:
                say(f"epoch {epoch + 1}/{EPOCHS} step {n_steps}/{per_rank_steps} loss {loss.item():.4f} "
                    f"{(time.time() - t_ep) / n_steps:.2f} s/step")
        if world > 1:
            dist.barrier()
        entry = {"epoch": epoch + 1, "loss": round(total / max(n_steps, 1), 4), "train_secs": round(time.time() - t_ep)}
        if main:
            keys = {}
            for split, items in evals.items():
                recs = predict_records(model, tok, items, device, max_len, head_max_len, True, parallel)
                entry[split] = score_all(recs)["per_question"]
                keys[split] = selection_key(entry[split])
            entry["dev_key"] = keys["dev"]
            if keys["dev"] > best_key:
                best_key, best_epoch = keys["dev"], epoch + 1
                save_checkpoint(model, tok, dict(cfg, max_len=max_len, head_max_len=head_max_len, fine_tuned=True,
                                                 temperature=[1.0, 1.0, 1.0], temperature_by_options={}, run=RUN,
                                                 epoch=epoch + 1, base=CFG["base"],
                                                 training={"source": "cartly s54", "base_repo": CFG["repo"],
                                                           "base_revision": CFG["revision"],
                                                           "subfolder": CFG.get("subfolder", ""),
                                                           "epochs_planned": EPOCHS, "epoch_saved": epoch + 1,
                                                           "train_items": len(train_items), "world_size": world,
                                                           "effective_batch": EFFECTIVE_BATCH}),
                                os.path.join(OUT, "best"))
                entry["saved_best"] = True
            entry["secs"] = round(time.time() - t_ep)
            log.append(entry)
            with open(os.path.join(OUT, "log.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
            say(f"epoch {epoch + 1} loss {entry['loss']} dev intent {entry['dev']['intent']['accuracy']} "
                f"dev_unseen intent {entry['dev_unseen']['intent']['accuracy']} ({entry['secs']} s)"
                f"{' [best]' if entry.get('saved_best') else ''}")
        epoch_secs = time.time() - t_ep
        es = torch.tensor([epoch_secs], device=device)
        if world > 1:
            dist.broadcast(es, 0)
            epoch_secs = float(es.item())

    if world > 1:
        dist.barrier()
    if not main:
        return
    # reload what was saved (fp16 weights, the file the laptop gets) and write fp32 raw logits for the splits
    del opt, scaler
    torch.cuda.empty_cache()
    best_dir = os.path.join(OUT, "best")
    if not os.path.isdir(best_dir):
        sys.exit("no epoch finished; nothing to write")
    model, tok, _ = load_checkpoint(best_dir)
    model.to(device)
    summary = {"run": RUN, "base": CFG["base"], "best_epoch": best_epoch, "epochs_done": len(log),
               "train_items": len(train_items), "hours": round((time.time() - T0) / 3600, 2), "preds": {}}
    for split in ("calib", "dev", "dev_unseen"):
        items = build_items(tok, read_rows(split), max_len, head_max_len)[0]
        recs = predict_records(model, tok, items, device, max_len, head_max_len, False, parallel)
        with open(os.path.join(OUT, f"preds_{split}.jsonl"), "w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")
        sc = score_all(recs)["per_question"]
        summary["preds"][split] = {q: v for q, v in sc.items()}
        say(f"{split} fp32: intent {sc['intent']['accuracy']} reference {sc['reference']['accuracy']} "
            f"brand_role {sc['brand_role']['accuracy']}")
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    say("done", json.dumps({k: summary[k] for k in ("best_epoch", "epochs_done", "hours")}))


if __name__ == "__main__":
    from huggingface_hub import snapshot_download
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "laya==0.4.10"], check=False)
    import importlib
    importlib.invalidate_caches()
    sub = CFG.get("subfolder") or ""
    pre = f"{sub}/" if sub else ""
    path = snapshot_download(CFG["repo"], revision=CFG["revision"],
                             allow_patterns=[pre + n for n in ("rl_agent_config.json", "model.safetensors", "tokenizer/*", "encoder/*")])
    base_dir = os.path.join(path, sub) if sub else path
    say(f"base checkpoint {CFG['repo']}@{CFG['revision'][:8]} {sub} -> {base_dir}")
    n_gpu = max(1, subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU "))
    if os.environ.get("ONE_GPU"):
        n_gpu = 1
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=worker, args=(r, n_gpu, base_dir)) for r in range(n_gpu)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    say("workers exited", [p.exitcode for p in procs])
