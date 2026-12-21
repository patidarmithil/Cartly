"""Step 3.7: product vectors on Kaggle T4 x2 (docs/03-offline-feature-pipeline.md, "S7").

- img: SigLIP2 base image encoder (google/siglip2-base-patch16-224, 768 dimensions) on every product image whose
  image role is not minimal. Needs nothing from steps 3.4 to 3.6, so it can run first.
- txt: Qwen3-Embedding-0.6B on the fixed text template built by scripts/kaggle/s37_build.py
  ("title. brand. category. key attributes. caption. first 60 words of description"), cut to 512 dimensions
  (the model is trained for shorter prefixes) and normalised. Documents get no instruction prefix; queries will
  get Qwen3-Embedding's "Instruct: ...\nQuery: ..." prefix at search time.

Input: the private dataset from s37_build.py with images.jsonl.gz (asin, img_url) and texts.jsonl.gz (asin, text).
PARTS (pasted by the build script) says which to run. One worker per GPU, each taking every second item; each
writes <part>_w<gpu>.npy (float16, L2-normalised rows) and <part>_w<gpu>_asins.json in the same order, plus a
stats file. Products whose image does not download are listed in img_w<gpu>_missing.json.

Env: EMB_LIMIT (per part, for a test run), DRY_RUN=1 (load inputs and download a few images only).
"""
import os, io, sys, json, time, gzip, glob, subprocess, urllib.request
from concurrent.futures import ThreadPoolExecutor

PARTS = "__PARTS__".split(",")
IMG_MODEL = "google/siglip2-base-patch16-224"
TXT_MODEL = "Qwen/Qwen3-Embedding-0.6B"
TXT_DIM = 512
LIMIT = int(os.environ.get("EMB_LIMIT", 0))
DRY = os.environ.get("DRY_RUN") == "1"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("emb_out")
T0 = time.time()


def load(name):
    hits = [h for pat in (f"{name}.jsonl.gz", f"{name}.jsonl")
            for h in glob.glob(f"/kaggle/input/**/{pat}", recursive=True) + glob.glob(pat)]
    if not hits:
        sys.exit(f"{name} not found; /kaggle/input holds: " +
                 repr([os.path.join(d, f) for d, _, fs in os.walk("/kaggle/input") for f in fs][:50]))
    opener = gzip.open if hits[0].endswith(".gz") else open
    with opener(hits[0], "rt", encoding="utf-8") as fh:
        rows = [json.loads(l) for l in fh]
    return rows[:LIMIT] if LIMIT else rows


def fetch(p):
    for _ in range(2):
        try:
            req = urllib.request.Request(p["img_url"], headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                return p["asin"], r.read()
        except Exception:
            time.sleep(1)
    return p["asin"], None


def save(part, gpu, asins, vecs, extra):
    import numpy as np
    np.save(os.path.join(OUT, f"{part}_w{gpu}.npy"), np.asarray(vecs, dtype=np.float16))
    with open(os.path.join(OUT, f"{part}_w{gpu}_asins.json"), "w") as fh:
        json.dump(asins, fh)
    stats = {"part": part, "gpu": gpu, "vectors": len(asins), "minutes": round((time.time() - T0) / 60, 1), **extra}
    with open(os.path.join(OUT, f"stats_{part}_w{gpu}.json"), "w") as fh:
        json.dump(stats, fh)
    print(json.dumps(stats), flush=True)


def run_img(gpu, n):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoModel, AutoProcessor
    items = load("images")[gpu::n]
    model = AutoModel.from_pretrained(IMG_MODEL, torch_dtype=torch.float16).to("cuda").eval()
    proc = AutoProcessor.from_pretrained(IMG_MODEL)
    asins, vecs, missing = [], [], []
    chunks = [items[i:i + 512] for i in range(0, len(items), 512)]
    pool, ahead = ThreadPoolExecutor(24), ThreadPoolExecutor(1)  # ahead downloads the next chunk while the GPU works
    get = lambda c: dict(pool.map(fetch, c))
    nxt = ahead.submit(get, chunks[0]) if chunks else None
    for k, chunk in enumerate(chunks):
        raw = nxt.result()
        nxt = ahead.submit(get, chunks[k + 1]) if k + 1 < len(chunks) else None
        ok = []
        for p in chunk:
            try:
                ok.append((p["asin"], Image.open(io.BytesIO(raw[p["asin"]])).convert("RGB")))
            except Exception:
                missing.append(p["asin"])
        for i in range(0, len(ok), 64):
            part = ok[i:i + 64]
            inputs = proc(images=[im for _, im in part], return_tensors="pt").to("cuda")
            with torch.inference_mode():
                v = model.get_image_features(pixel_values=inputs["pixel_values"].half())
                if not torch.is_tensor(v):  # newer transformers return an output object; the vector is pooler_output
                    v = v.pooler_output
            vecs.extend(F.normalize(v.float(), dim=-1).cpu().numpy())
            asins.extend(a for a, _ in part)
        print(f"img gpu{gpu}: {len(asins)}/{len(items)} missing {len(missing)}", flush=True)
    with open(os.path.join(OUT, f"img_w{gpu}_missing.json"), "w") as fh:
        json.dump(missing, fh)
    save("img", gpu, asins, vecs, {"missing": len(missing), "dim": len(vecs[0]) if vecs else 0})


def run_txt(gpu, n):
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModel
    items = load("texts")[gpu::n]
    items.sort(key=lambda p: len(p["text"]))  # similar lengths batch together with less padding
    tok = AutoTokenizer.from_pretrained(TXT_MODEL, padding_side="left")
    model = AutoModel.from_pretrained(TXT_MODEL, torch_dtype=torch.float16).to("cuda").eval()
    asins, vecs = [], []
    for i in range(0, len(items), 128):
        part = items[i:i + 128]
        inputs = tok([p["text"] for p in part], padding=True, truncation=True, max_length=256,
                     return_tensors="pt").to("cuda")
        with torch.inference_mode():
            h = model(**inputs).last_hidden_state
        v = h[:, -1]  # last-token pooling, as Qwen3-Embedding is trained; left padding puts the last token at -1
        vecs.extend(F.normalize(v[:, :TXT_DIM].float(), dim=-1).cpu().numpy())
        asins.extend(p["asin"] for p in part)
        if (i // 128) % 50 == 0:
            print(f"txt gpu{gpu}: {len(asins)}/{len(items)}", flush=True)
    save("txt", gpu, asins, vecs, {"dim": TXT_DIM})


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    print(f"parts {PARTS}: " + ", ".join(f"{p} {len(load('images' if p == 'img' else 'texts'))}" for p in PARTS),
          flush=True)
    if DRY:
        imgs = load("images")[:20] if "img" in PARTS else []
        with ThreadPoolExecutor(16) as ex:
            got = dict(ex.map(fetch, imgs))
        print(f"images: {sum(v is not None for v in got.values())} of {len(got)}")
        if "txt" in PARTS:
            print(load("texts")[0]["text"])
        sys.exit(0)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.57", "accelerate", "pillow",
                    "sentencepiece", "protobuf"], check=False)
    n_gpu = max(1, subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU "))

    def start(g):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(g)
        for part in PARTS:
            {"img": run_img, "txt": run_txt}[part](g, n_gpu)

    import multiprocessing as mp
    procs = [mp.get_context("fork").Process(target=start, args=(g,)) for g in range(n_gpu)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    print(f"workers exited {[p.exitcode for p in procs]} after {(time.time() - T0) / 60:.1f} min", flush=True)
