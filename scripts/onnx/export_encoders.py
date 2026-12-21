"""Export the two query-side text encoders to ONNX (fp32), so ONNX Runtime can serve them.

    python -X utf8 scripts/onnx/export_encoders.py [txt] [img]

Writes models/onnx/qwen3_emb.onnx and models/onnx/siglip2_text.onnx. Each graph ends in the pooled, cut and
L2-normalised vector, so the runtime does no maths of its own:
- qwen3_emb:    input_ids, attention_mask (left padded) -> vec [batch, 512], last-token pooling
- siglip2_text: input_ids (padded to 64)                -> vec [batch, 768]
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from backend.app.config import settings  # noqa: E402

OUT = ROOT / "models" / "onnx"
OPSET = 18


class QwenPool(torch.nn.Module):
    def __init__(self, model, dim):
        super().__init__()
        self.model, self.dim = model, dim

    def forward(self, input_ids, attention_mask):
        h = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
        return F.normalize(h[:, -1, :self.dim], dim=-1)


class SiglipText(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        out = self.model.get_text_features(input_ids=input_ids)
        v = out if torch.is_tensor(out) else out.pooler_output
        return F.normalize(v, dim=-1)


def export(module, args, names, dynamic, path):
    module.eval()
    with torch.inference_mode():
        torch.onnx.export(module, args, str(path), input_names=names, output_names=["vec"],
                          dynamic_axes=dynamic, opset_version=OPSET, dynamo=False)
    print("wrote", path, round(path.stat().st_size / 1e6, 1), "MB",
          "+ data" if path.with_suffix(".onnx.data").exists() else "")


def main(parts):
    cfg = settings()["encoders"]
    OUT.mkdir(parents=True, exist_ok=True)
    if "txt" in parts:
        m = AutoModel.from_pretrained(cfg["txt_model"], dtype=torch.float32, attn_implementation="eager")
        ids = torch.randint(100, 1000, (2, 20))
        mask = torch.ones_like(ids)
        export(QwenPool(m, int(cfg["txt_dim"])), (ids, mask), ["input_ids", "attention_mask"],
               {"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "vec": {0: "batch"}},
               OUT / "qwen3_emb.onnx")
    if "img" in parts:
        m = AutoModel.from_pretrained(cfg["img_model"], dtype=torch.float32)
        m.vision_model = None
        ids = torch.randint(100, 1000, (2, 64))
        export(SiglipText(m), (ids,), ["input_ids"], {"input_ids": {0: "batch"}, "vec": {0: "batch"}},
               OUT / "siglip2_text.onnx")


if __name__ == "__main__":
    main(sys.argv[1:] or ["txt", "img"])
