"""One-pass Laya: the fine-tuned Laya encoder reads the state once and a small head per question answers (step 5.5).

Why: Laya proper encodes `[question and option texts] + state` once per question, about 880 tokens a turn, and took
2.0 s (ml-base, ONNX) on two laptop cores against a 600 ms budget on the VM. Here the state is encoded once (about 47
tokens, 0.12 s) and every question of `questions.QUESTIONS` gets its own attention pooling and linear layer over
the shared hidden states. The option texts are no longer read: the heads learn the fixed options of our pack.

Shared, unchanged, by the Kaggle training kernel (scripts/kaggle/s55_build.py pastes this file into it, so it must
not import from this repository), by the laptop evaluation and by the router. Without torch only the encoding and
the label helpers are available, which is all the ONNX runtime needs.

Input:  [CLS] + tokens of json.dumps(state, ensure_ascii=False) + [SEP]   (the same text Laya reads as its state)
Output: one logits vector per batch row, the questions' options concatenated in `spec` order; `split` cuts it up.
Labels: choice options in `criteria` order, score levels 0..n-1, noul ["false", "true"] (as eval/laya_metrics.py).
"""
import json
import math

MAX_LEN = 256


def options(q):
    """Option labels in canonical order for one question definition of questions.QUESTIONS."""
    if q["type"] == "noul":
        return ["false", "true"]
    if q["type"] == "score":
        return [str(i) for i in range(len(q["criteria"]))]
    return list(q["criteria"])


def make_spec(questions):
    """[(qid, type, options)] in a fixed order: the layout of the model's output."""
    return [(qid, q["type"], options(q)) for qid, q in questions.items()]


def label_index(spec_entry, value):
    """Index of the true option for a label value from `expected`."""
    _qid, t, opts = spec_entry
    if t == "noul":
        return 1 if value else 0
    return opts.index(str(value))


def state_text(state):
    return state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)


def encode(tok, state, max_len=MAX_LEN):
    """Token ids for one state: [CLS] state [SEP], the state cut to fit `max_len`."""
    text = state_text(state)
    if getattr(tok, "mask_token", None):
        text = text.replace(tok.mask_token, " ")
    ids = tok(text, add_special_tokens=False)["input_ids"][: max_len - 2]
    return [tok.cls_token_id] + ids + [tok.sep_token_id]


def split(logits_row, spec):
    """{qid: logits list} from one concatenated output row."""
    out, o = {}, 0
    for qid, _t, opts in spec:
        out[qid] = [float(v) for v in logits_row[o:o + len(opts)]]
        o += len(opts)
    return out


try:
    import torch
    from torch import nn
except ImportError:  # the ONNX runtime needs none of what follows
    torch = None

if torch is not None:

    class HeadsModel(nn.Module):
        """Encoder + per-question attention pooling + per-question linear layer."""

        def __init__(self, encoder, spec, dropout=0.1):
            super().__init__()
            self.encoder = encoder
            self.spec = [tuple(s) for s in spec]
            d = encoder.config.hidden_size
            # zero queries start every question as plain mean pooling over the state's tokens
            self.queries = nn.Parameter(torch.zeros(len(spec), d))
            self.norm = nn.LayerNorm(d)
            self.drop = nn.Dropout(dropout)
            self.out = nn.ModuleList([nn.Linear(d, len(opts)) for _q, _t, opts in spec])

        def forward(self, input_ids, attention_mask):
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            h = h.float()
            scores = torch.einsum("bld,nd->bnl", h, self.queries) / math.sqrt(h.size(-1))
            scores = scores.masked_fill(attention_mask[:, None, :] == 0, -1e4)
            pooled = torch.einsum("bnl,bld->bnd", torch.softmax(scores, -1), h)
            pooled = self.drop(self.norm(pooled))
            return torch.cat([lin(pooled[:, i]) for i, lin in enumerate(self.out)], -1)

    def collate(batch_ids, pad_id):
        L = max(len(x) for x in batch_ids)
        ids = torch.full((len(batch_ids), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(batch_ids), L), dtype=torch.long)
        for i, x in enumerate(batch_ids):
            ids[i, : len(x)] = torch.tensor(x)
            att[i, : len(x)] = 1
        return ids, att

    def heads_state(model):
        """The weights that are not the encoder's."""
        return {k: v for k, v in model.state_dict().items() if not k.startswith("encoder.")}

    def save(model, tok, path, meta):
        """encoder/ (transformers, fp16), tokenizer/, heads.safetensors (fp32), heads_config.json."""
        import os
        os.makedirs(path, exist_ok=True)
        model.encoder.half().save_pretrained(os.path.join(path, "encoder"))
        model.encoder.float()
        tok.save_pretrained(os.path.join(path, "tokenizer"))
        from safetensors.torch import save_file
        save_file({k: v.detach().float().cpu().contiguous() for k, v in heads_state(model).items()},
                  os.path.join(path, "heads.safetensors"))
        with open(os.path.join(path, "heads_config.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(meta, spec=model.spec, max_len=MAX_LEN), fh, indent=1)

    def load(path):
        """(model in fp32 eval mode, tokenizer, config) from a folder written by `save`."""
        import os
        from transformers import AutoModel, AutoTokenizer
        cfg = json.load(open(os.path.join(path, "heads_config.json"), encoding="utf-8"))
        enc = AutoModel.from_pretrained(os.path.join(path, "encoder"), dtype=torch.float32, attn_implementation="sdpa")
        model = HeadsModel(enc, cfg["spec"])
        from safetensors.torch import load_file
        missing = model.load_state_dict(load_file(os.path.join(path, "heads.safetensors")), strict=False)
        assert not missing.unexpected_keys and all(k.startswith("encoder.") for k in missing.missing_keys), missing
        tok = AutoTokenizer.from_pretrained(os.path.join(path, "tokenizer"))
        return model.eval(), tok, cfg
