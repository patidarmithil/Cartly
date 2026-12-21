"""Query-side encoders that match the offline product vectors (scripts/kaggle/s37_embed_template.py).

- TextEncoder: Qwen3-Embedding-0.6B, query format "Instruct: ...\\nQuery:...", left padding, last-token pooling,
  first `txt_dim` dimensions, L2-normalised. Documents were embedded with no instruction (`instruction=False`).
- ImageTextEncoder: SigLIP2 text tower (lower-cased text, padded to 64 tokens), compared against the image vectors.
- ImageEncoder: SigLIP2 image tower for uploaded pictures.

Models load lazily on first use and are shared through the get_* functions. Settings come from the `encoders`
section of config/settings.yaml. The two text encoders run through ONNX Runtime when `onnx.txt` / `onnx.img` name
a variant whose file exists in `onnx.dir` (built by scripts/onnx/); otherwise they fall back to torch on CPU, in fp32
unless `int8: true` (torch dynamic quantisation of the Linear layers).
"""

from __future__ import annotations

import threading
from collections import OrderedDict

import numpy as np

from ..config import settings

IMG_TOKENS = 64


def _cfg() -> dict:
    return settings()["encoders"]


def _norm_text(text: str, lower: bool = False) -> str:
    t = " ".join(str(text).split())
    return t.lower() if lower else t


class _LRU:
    """Small thread-safe LRU keyed by (model, normalised text); cached vectors are read-only."""

    def __init__(self, size: int):
        self.size = size
        self._d: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            v = self._d.get(key)
            if v is not None:
                self._d.move_to_end(key)
            return v

    def put(self, key, value):
        if self.size <= 0:
            return
        value.setflags(write=False)
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            while len(self._d) > self.size:
                self._d.popitem(last=False)

    def __len__(self):
        return len(self._d)


_CACHE: _LRU | None = None
_CACHE_LOCK = threading.Lock()


def _cache() -> _LRU:
    global _CACHE
    with _CACHE_LOCK:
        if _CACHE is None:
            _CACHE = _LRU(int(_cfg().get("cache_size", 10000)))
        return _CACHE


def _set_threads(threads: int | None) -> None:
    import torch

    n = int(threads or _cfg().get("threads", 2))
    torch.set_num_threads(n)


def _ort_session(name: str, key: str, threads: int | None):
    """ONNX Runtime session for `<name>_<variant>.onnx`, or None when ONNX is off or the file is missing."""
    from ..config import ROOT

    o = _cfg().get("onnx") or {}
    variant = o.get(key)
    if not variant:
        return None, None
    path = ROOT / o.get("dir", "models/onnx") / f"{name}_{variant}.onnx"
    if not path.exists():
        return None, None
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = int(threads or _cfg().get("threads", 2))
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"]), f"onnx-{variant}"


def _quantize(model):
    import torch

    return torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)


def _features(out):
    """get_*_features returns a tensor on older transformers and an output object (pooler_output) on newer ones."""
    import torch

    return out if torch.is_tensor(out) else out.pooler_output


class _Base:
    model_id: str
    dim: int

    def __init__(self, model_id: str, dim: int, threads: int | None, int8: bool | None, use_cache: bool):
        cfg = _cfg()
        self.model_id = model_id
        self.dim = dim
        self.threads = threads
        self.int8 = bool(cfg.get("int8", False) if int8 is None else int8)
        self.use_cache = use_cache
        self.sess = None
        self._lock = threading.Lock()  # loading and forward passes are serialised; the model is not re-entrant-safe
        self._loaded = False

    def _ensure(self):
        if not self._loaded:
            with self._lock:
                if not self._loaded:
                    _set_threads(self.threads)
                    self._load()
                    self._loaded = True

    def _load(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def set_threads(self, threads: int) -> None:
        """Torch threads change in place; an ONNX session is rebuilt on next use."""
        self.threads = threads
        _set_threads(threads)
        if self.sess is not None:
            with self._lock:
                self.sess, self._loaded = None, False

    @property
    def backend(self) -> str:
        """Cache tag: which weights produce the vectors (torch fp32, torch int8 or an ONNX variant)."""
        self._ensure()
        return self._backend

    # --- public API -------------------------------------------------------------------------------------------
    def _key(self, text: str) -> tuple:
        raise NotImplementedError

    def _encode_texts(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def encode(self, text: str) -> np.ndarray:
        return self.encode_batch([text], batch_size=1)[0]

    def encode_batch(self, texts, batch_size: int = 32) -> np.ndarray:
        texts = list(texts)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        cache = _cache() if self.use_cache else None
        todo: dict[tuple, list[int]] = {}
        for i, t in enumerate(texts):
            key = self._key(t)
            hit = cache.get(key) if cache else None
            if hit is not None:
                out[i] = hit
            else:
                todo.setdefault(key, []).append(i)
        if todo:
            self._ensure()
            keys = list(todo)
            # one representative text per unique key, sorted by length so a batch pads little
            reps = [texts[todo[k][0]] for k in keys]
            order = sorted(range(len(keys)), key=lambda j: len(reps[j]))
            for s in range(0, len(order), batch_size):
                idx = order[s:s + batch_size]
                with self._lock:
                    vecs = self._encode_texts([reps[j] for j in idx])
                for j, v in zip(idx, vecs):
                    for i in todo[keys[j]]:
                        out[i] = v
                    if cache:
                        cache.put(keys[j], v.copy())
        return out


class TextEncoder(_Base):
    """Qwen3-Embedding query encoder. `instruction=False` gives the document-side encoding (no prefix)."""

    def __init__(self, model_id=None, dim=None, max_tokens=None, instruction=None, threads=None, int8=None,
                 use_cache=True):
        cfg = _cfg()
        super().__init__(model_id or cfg["txt_model"], int(dim or cfg["txt_dim"]), threads, int8, use_cache)
        self.max_tokens = int(max_tokens or cfg.get("txt_max_tokens", 64))
        self.instruction = instruction if instruction is not None else cfg["txt_instruction"]

    def _load(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(self.model_id, padding_side="left")
        self.sess, self._backend = _ort_session("qwen3_emb", "txt", self.threads)
        if self.sess is not None:
            return
        self.model = AutoModel.from_pretrained(self.model_id, torch_dtype=torch.float32).eval()
        if self.int8:
            self.model = _quantize(self.model)
        self._backend = "torch-int8" if self.int8 else "torch"

    def format(self, query: str, instruction: bool = True) -> str:
        q = _norm_text(query)
        return f"Instruct: {self.instruction}\nQuery:{q}" if instruction else q

    def _key(self, text: str) -> tuple:
        return (self.model_id, self.backend, _norm_text(text))

    def _encode_texts(self, texts: list[str], max_length: int | None = None) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        if self.sess is not None:
            e = self.tok(texts, padding=True, truncation=True, max_length=max_length or self.max_tokens,
                         return_tensors="np")
            return self.sess.run(None, {"input_ids": e["input_ids"].astype(np.int64),
                                        "attention_mask": e["attention_mask"].astype(np.int64)})[0]
        inputs = self.tok(texts, padding=True, truncation=True, max_length=max_length or self.max_tokens,
                          return_tensors="pt")
        with torch.inference_mode():
            h = self.model(**inputs).last_hidden_state
        v = h[:, -1][:, :self.dim].float()  # left padding puts the last real token at -1
        return F.normalize(v, dim=-1).numpy()

    def encode_batch(self, texts, batch_size: int = 32, instruction: bool = True) -> np.ndarray:
        """Queries by default (instruction prefix added here). Pass instruction=False for document text."""
        return super().encode_batch([self.format(t, instruction) for t in texts], batch_size)

    def encode(self, text: str, instruction: bool = True) -> np.ndarray:
        return self.encode_batch([text], batch_size=1, instruction=instruction)[0]

    def encode_documents(self, texts, batch_size: int = 16, max_length: int = 256) -> np.ndarray:
        """Offline-equivalent document encoding: no prefix, no cache, 256-token cut like the Kaggle run."""
        self._ensure()
        texts = list(texts)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for s in range(0, len(texts), batch_size):
            with self._lock:
                out[s:s + batch_size] = self._encode_texts(texts[s:s + batch_size], max_length=max_length)
        return out


class ImageTextEncoder(_Base):
    """SigLIP2 text tower: lower-cased text, padding='max_length', 64 tokens."""

    def __init__(self, model_id=None, dim=None, threads=None, int8=None, use_cache=True):
        cfg = _cfg()
        super().__init__(model_id or cfg["img_model"], int(dim or cfg["img_dim"]), threads, int8, use_cache)

    def _load(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(self.model_id)
        self.sess, self._backend = _ort_session("siglip2_text", "img", self.threads)
        if self.sess is not None:
            return
        self._backend = "torch-int8" if self.int8 else "torch"
        model = AutoModel.from_pretrained(self.model_id, torch_dtype=torch.float32).eval()
        # only the text tower is needed here; drop the vision tower to save memory
        if hasattr(model, "vision_model"):
            model.vision_model = None
        self.model = _quantize(model) if self.int8 else model

    def _key(self, text: str) -> tuple:
        return (self.model_id, self.backend, _norm_text(text, lower=True))

    def _encode_texts(self, texts: list[str]) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        if self.sess is not None:
            e = self.tok([_norm_text(t, lower=True) for t in texts], padding="max_length", max_length=IMG_TOKENS,
                         truncation=True, return_tensors="np")
            return self.sess.run(None, {"input_ids": e["input_ids"].astype(np.int64)})[0]
        inputs = self.tok([_norm_text(t, lower=True) for t in texts], padding="max_length", max_length=IMG_TOKENS,
                          truncation=True, return_tensors="pt")
        with torch.inference_mode():
            v = _features(self.model.get_text_features(input_ids=inputs["input_ids"]))
        return F.normalize(v.float(), dim=-1).numpy()


class ImageEncoder:
    """SigLIP2 image tower for uploaded pictures."""

    def __init__(self, model_id=None, dim=None, threads=None, int8=None):
        cfg = _cfg()
        self.model_id = model_id or cfg["img_model"]
        self.dim = int(dim or cfg["img_dim"])
        self.threads = threads
        self.int8 = bool(cfg.get("int8", False) if int8 is None else int8)
        self._lock = threading.Lock()
        self._loaded = False

    def _ensure(self):
        if not self._loaded:
            with self._lock:
                if not self._loaded:
                    import torch
                    from transformers import AutoImageProcessor, AutoModel

                    _set_threads(self.threads)
                    self.proc = AutoImageProcessor.from_pretrained(self.model_id)
                    model = AutoModel.from_pretrained(self.model_id, torch_dtype=torch.float32).eval()
                    if hasattr(model, "text_model"):
                        model.text_model = None
                    self.model = _quantize(model) if self.int8 else model
                    self._loaded = True

    def encode_image(self, image) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        self._ensure()
        inputs = self.proc(images=[image.convert("RGB")], return_tensors="pt")
        with self._lock, torch.inference_mode():
            v = _features(self.model.get_image_features(pixel_values=inputs["pixel_values"]))
        return F.normalize(v.float(), dim=-1)[0].numpy()


_TXT: TextEncoder | None = None
_IMGTXT: ImageTextEncoder | None = None
_IMG: ImageEncoder | None = None
_GET_LOCK = threading.Lock()


def get_text_encoder() -> TextEncoder:
    global _TXT
    with _GET_LOCK:
        if _TXT is None:
            _TXT = TextEncoder()
        return _TXT


def get_image_text_encoder() -> ImageTextEncoder:
    global _IMGTXT
    with _GET_LOCK:
        if _IMGTXT is None:
            _IMGTXT = ImageTextEncoder()
        return _IMGTXT


def get_image_encoder() -> ImageEncoder:
    global _IMG
    with _GET_LOCK:
        if _IMG is None:
            _IMG = ImageEncoder()
        return _IMG
