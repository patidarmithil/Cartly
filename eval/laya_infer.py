"""Exact raw logits from a Laya checkpoint, for evaluation on the laptop (eval/laya_g1.py).

The package's `predict` rounds probabilities to four decimals, so a fine-tuned model's answers mostly come back as
1.0 or 0.0 and tie: that lowers AUC and blurs the reliability table. This runs the same forward as the training
kernel (scripts/kaggle/s54_laya_train_template.py, `build_items` and `predict_records`, which keep their own copy so
the kernel stays one file) and keeps the logits as they are.
"""


def labels_of(q):
    """Option labels in canonical order for an internal question (`laya.train.to_internal`)."""
    crit = q["crit"]
    if q["t"] == "noul":
        return ["false", "true"]
    return list(map(str, crit.keys())) if isinstance(crit, dict) else [str(i) for i in range(len(crit))]


def build_items(tok, turns, max_len, head_max_len):
    """Items for (id, lang, state, questions, expected) turns; only labelled questions."""
    from laya.train import encode_state, make_item, target_from_expected, to_internal
    items = []
    for tid, lang, state, questions, expected in turns:
        state_ids = encode_state(tok, state, max_len)
        for qid, question in questions.items():
            if qid not in expected:
                continue
            q = to_internal(qid, question)
            target = target_from_expected(q, expected[qid])
            item, reason = make_item(tok, q, target, state_ids, head_max_len, max_len)
            if reason:
                raise ValueError(f"{tid} {qid}: {reason}")
            item.update(qid=qid, rid=tid, lang=lang, t=q["t"], opts=labels_of(q),
                        y=max(range(len(target)), key=lambda i: target[i]))
            items.append(item)
    return items


def load(model_dir):
    """(model, tok, cfg) in fp32 on CPU, eval mode."""
    from laya.train import load_checkpoint
    model, tok, cfg = load_checkpoint(model_dir)
    model.eval()
    return model, tok, cfg


def predict_records(model, tok, cfg, items, batch=16):
    import torch
    from laya.common import collate_items, uses_parallel_layout
    from laya.train import _forward, encode_item
    max_len, head_max_len = cfg.get("max_len", 512), cfg.get("head_max_len", 192)
    parallel = uses_parallel_layout(cfg)
    recs = []
    with torch.no_grad():
        for s in range(0, len(items), batch):
            chunk = items[s:s + batch]
            b = collate_items([[encode_item(tok, it, max_len, head_max_len, parallel=parallel) for it in chunk]],
                              tok.pad_token_id)
            logits = _forward(model, b, torch.device("cpu"), False, False).numpy()
            for row, it in zip(logits, chunk):
                recs.append({"id": it["rid"], "qid": it["qid"], "t": it["t"], "opts": it["opts"], "y": it["y"],
                             "z": [round(float(v), 5) for v in row[:it["k"]]], "lang": it["lang"]})
    return recs
