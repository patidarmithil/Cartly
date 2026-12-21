"""Export a fine-tuned Laya checkpoint to ONNX (fp32) and make its weight-only 8-bit copy (Phase 5, step 5.5).

    .venv-laya\\Scripts\\python.exe -I -X utf8 scripts/onnx/export_laya.py en-base [ml-base] [--no-w8]

Run it with the .venv-laya Python (it needs `laya`). laya 0.4.10 ships an ONNX runtime (`laya.ONNXAgent`, extra
`laya[onnx]`) but no exporter, so the graph is traced here with torch.onnx.export, the way
scripts/onnx/export_encoders.py does the encoders. The graph takes the five sequential-layout inputs the package's
ONNXAgent feeds (input_ids, attention_mask, marker_pos, marker_mask, qtype) and returns its two outputs (logits,
act_logits), so either `laya.load(model_dir, backend="onnx", onnx_path=...)` or our own session can run it.

`heads` (or any folder name under models/laya/ holding heads_config.json) exports the one-pass heads model of
backend/app/understand/laya_heads.py instead: inputs input_ids and attention_mask, output `logits` (all questions'
options concatenated in the spec order). It runs in the main Python as well as in .venv-laya.

Writes models/onnx/laya/<candidate>_fp32.onnx and <candidate>_w8.onnx (MatMulNBits, block 32, accuracy level 4,
the setting that kept the text encoder's G2 results identical; dynamic int8 hurt the encoders badly and is not
made here).
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "models" / "onnx" / "laya"
OPSET = 18



def export(name):
    import torch
    from laya.train import load_checkpoint

    model, tok, cfg = load_checkpoint(str(ROOT / "models" / "laya" / name))
    model.eval().float()
    # the head's nn.TransformerEncoderLayer takes a fused fast path in eval mode that ONNX cannot export
    torch.backends.mha.set_fastpath_enabled(False)

    class Graph(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask, marker_pos, marker_mask, qtype):
            return self.m(input_ids, attention_mask, marker_pos, marker_mask, qtype)

    n, L, k = 2, 40, 4
    args = (torch.randint(1000, 5000, (n, L)), torch.ones(n, L, dtype=torch.long),
            torch.tensor([[3, 6, 9, 12]] * n), torch.ones(n, k, dtype=torch.bool), torch.tensor([0, 1]))
    args[1][1, 30:] = 0
    names = ["input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype"]
    dyn = {"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
           "marker_pos": {0: "batch", 1: "opts"}, "marker_mask": {0: "batch", 1: "opts"}, "qtype": {0: "batch"},
           "logits": {0: "batch", 1: "opts"}, "act_logits": {0: "batch"}}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}_fp32.onnx"
    with torch.no_grad():
        torch.onnx.export(Graph(model), args, str(path), input_names=names, output_names=["logits", "act_logits"],
                          dynamic_axes=dyn, opset_version=OPSET, dynamo=False)
    # one external data file, like the encoders
    import onnx
    m = onnx.load(str(path))
    for f in OUT.glob(f"{name}_fp32.onnx*"):
        if f != path:
            f.unlink()
    onnx.save_model(m, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=path.name + ".data", size_threshold=1024)
    print("wrote", path.name, round((path.stat().st_size + Path(str(path) + ".data").stat().st_size) / 1e6), "MB")
    return path


def export_heads(name):
    import torch
    sys.path.insert(0, str(ROOT))
    from backend.app.understand import laya_heads as H

    model, _tok, _cfg = H.load(str(ROOT / "models" / "laya" / name))
    ids = torch.randint(1000, 5000, (2, 40))
    att = torch.ones_like(ids)
    att[1, 30:] = 0
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}_fp32.onnx"
    with torch.no_grad():
        torch.onnx.export(model, (ids, att), str(path), input_names=["input_ids", "attention_mask"],
                          output_names=["logits"], opset_version=OPSET, dynamo=False,
                          dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                                        "logits": {0: "batch"}})
    import onnx
    m = onnx.load(str(path))
    for f in OUT.glob(f"{name}_fp32.onnx*"):
        if f != path:
            f.unlink()
    onnx.save_model(m, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=path.name + ".data", size_threshold=1024)
    print("wrote", path.name, round((path.stat().st_size + Path(str(path) + ".data").stat().st_size) / 1e6), "MB")


def w8(name):
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    m = onnx.load(str(OUT / f"{name}_fp32.onnx"))
    q = MatMulNBitsQuantizer(m, bits=8, block_size=32, is_symmetric=True, accuracy_level=4)
    q.process()
    path = OUT / f"{name}_w8.onnx"
    onnx.save_model(q.model.model, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=path.name + ".data", size_threshold=1024)
    print("wrote", path.name, round((path.stat().st_size + Path(str(path) + ".data").stat().st_size) / 1e6), "MB")


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or ["en-base", "ml-base"]
    for nm in names:
        if (ROOT / "models" / "laya" / nm / "heads_config.json").exists():
            export_heads(nm)
        else:
            export(nm)
        if "--no-w8" not in sys.argv:
            w8(nm)
