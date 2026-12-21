"""Make quantized copies of the exported encoders in models/onnx/.

    python -X utf8 scripts/onnx/quantize_encoders.py [qwen3_emb] [siglip2_text]

Variants per model (<name>_<variant>.onnx):
- w8:  weight-only 8-bit (MatMulNBits, block 32, accuracy level 4: activations int8 per block inside the kernel)
- w4:  weight-only 4-bit, same settings
- dyn8: ORT dynamic quantization, int8 weights per channel, int8 activations per tensor
"""

import sys
from pathlib import Path

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

D = Path(__file__).resolve().parents[2] / "models" / "onnx"


def save(model, path):
    onnx.save_model(model, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=path.name + ".data", size_threshold=1024)
    print("wrote", path.name, round((path.stat().st_size + Path(str(path) + ".data").stat().st_size) / 1e6), "MB")


def nbits(name, bits):
    m = onnx.load(str(D / f"{name}_fp32.onnx"))
    q = MatMulNBitsQuantizer(m, bits=bits, block_size=32, is_symmetric=True, accuracy_level=4)
    q.process()
    save(q.model.model, D / f"{name}_w{bits}.onnx")


def dyn8(name):
    out = D / f"{name}_dyn8.onnx"
    quantize_dynamic(str(D / f"{name}_fp32.onnx"), str(out), weight_type=QuantType.QInt8, per_channel=True,
                     op_types_to_quantize=["MatMul"], use_external_data_format=True)
    print("wrote", out.name)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["qwen3_emb", "siglip2_text"]:
        nbits(name, 8)
        nbits(name, 4)
        dyn8(name)
