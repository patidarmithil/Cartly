"""Grocery pack read: the optional `minimal` read from docs/03, for diet claims and the veg mark.
Runs as a private Kaggle GPU script on T4 x2, with Qwen3-VL-4B-Instruct (the step 3.3 model).

The step 3.3 pilot asked the model for diet marks directly, and it guessed claims from how a pack looks ("vegan"
for a muesli, "organic" for dates): precision 61% on G5. This read asks only for what is printed: the words on
the pack, the colour of the Indian veg / non-veg symbol, and claims written out as words. The merge step reads
claims from the printed words with the same rules as the title, so the model's own judgement never adds a claim.

Input: products.jsonl.gz (asin, title, img_url) from the private dataset built by scripts/kaggle/s39_build.py.
Images are fetched at full size, since the veg symbol is small. One worker per GPU, each taking every second
product; one line per product appended to /kaggle/working/pack_<run>_w<gpu>.jsonl.

The build script pastes the ASINs already read by earlier runs in place of __DONE__, so a run that stopped on its
budget is carried on by the next. Workers stop starting new chunks after PACK_BUDGET_S seconds, so the output is
saved even when the weekly GPU quota is nearly spent.

Env: PACK_BUDGET_S (default 3 h), PACK_BATCH (8), PACK_LIMIT (for a test run), DRY_RUN=1 (download and prompt only).
"""
import os, io, sys, json, time, re, gzip, glob, base64, subprocess, urllib.request
from concurrent.futures import ThreadPoolExecutor

MODEL = "Qwen/Qwen3-VL-4B-Instruct"
RUN = "__RUN__"
DONE = set(json.loads(gzip.decompress(base64.b64decode("__DONE__")).decode()))
BUDGET_S = float(os.environ.get("PACK_BUDGET_S", 3 * 3600))
BATCH = int(os.environ.get("PACK_BATCH", 8))
LIMIT = int(os.environ.get("PACK_LIMIT", 0))
DRY = os.environ.get("DRY_RUN") == "1"
CHUNK = 128
MAX_PIXELS = 640 * 32 * 32  # about 800 x 800, still enough to see the veg symbol
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("pack_out")
T0 = float(os.environ.get("PACK_T0", time.time()))

SCHEMA = {
    "pack_text": "the main words printed on the front of the pack, at most 40 words, \"\" if none",
    "veg_symbol": "India's food-type mark is a small square outline with a filled circle or triangle inside. "
                  "\"green\" if it is green, \"brown\" if it is brown or red, \"none\" if no such mark is visible",
    "printed_claims": "diet claims printed as words on the pack, only from: vegan, sugar free, no added sugar, "
                      "gluten free, organic, keto, jain, high protein; [] if none is printed",
}


def prompt(p):
    keys = "\n".join(f'  "{k}": {v}' for k, v in SCHEMA.items())
    return (f"You read food pack photos for a shopping catalog.\nProduct title: {p['title']}\n"
            f"Look at the image and return only a JSON object with these keys:\n{{\n{keys}\n}}\n"
            "Report only what is printed or visible on the pack. Do not infer a claim from the kind of food. "
            "No text outside the JSON.")


def full_size(url):
    # m.media-amazon.com/images/I/<id>._AC_UL320_.jpg -> the original upload
    return re.sub(r"\._[^/]*_\.(jpg|png|jpeg)$", r".\1", url)


def fetch(p):
    for url in (full_size(p["img_url"]), p["img_url"]):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                return p["asin"], r.read()
        except Exception:
            time.sleep(1)
    return p["asin"], None


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def load_items():
    hits = [h for pat in ("products.jsonl.gz", "products.jsonl")
            for h in glob.glob(f"/kaggle/input/**/{pat}", recursive=True) + glob.glob(pat)]
    if not hits:
        sys.exit("products file not found")
    opener = gzip.open if hits[0].endswith(".gz") else open
    with opener(hits[0], "rt", encoding="utf-8") as fh:
        items = [json.loads(l) for l in fh]
    items = [p for p in items if p["asin"] not in DONE]
    return items[:LIMIT] if LIMIT else items


def worker(gpu, n_workers):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText

    items = load_items()[gpu::n_workers]
    proc = AutoProcessor.from_pretrained(MODEL, max_pixels=MAX_PIXELS)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(MODEL, torch_dtype=torch.float16, device_map={"": 0}).eval()

    def run(chunk, images):
        msgs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt(p)}]}] for p in chunk]
        texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        inputs = proc(text=texts, images=[[images[p["asin"]]] for p in chunk], return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=220, do_sample=False)
        return proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def run_safe(chunk, images):
        try:
            return run(chunk, images)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(chunk) == 1:
                return ["ERROR out of memory"]
            h = len(chunk) // 2
            return run_safe(chunk[:h], images) + run_safe(chunk[h:], images)
        except Exception as e:
            return [f"ERROR {e!r}"[:300]] * len(chunk)

    chunks = [items[i:i + CHUNK] for i in range(0, len(items), CHUNK)]
    pool, ahead = ThreadPoolExecutor(24), ThreadPoolExecutor(1)
    get = lambda c: dict(pool.map(fetch, c))
    nxt = ahead.submit(get, chunks[0]) if chunks else None
    n = ok = no_img = 0
    t_run = time.time()
    with open(os.path.join(OUT, f"pack_{RUN}_w{gpu}.jsonl"), "a", encoding="utf-8") as fh:
        for k, chunk in enumerate(chunks):
            raw = nxt.result()
            if time.time() - T0 > BUDGET_S:
                break
            nxt = ahead.submit(get, chunks[k + 1]) if k + 1 < len(chunks) else None
            images = {}
            for a, b in raw.items():
                try:
                    images[a] = Image.open(io.BytesIO(b)).convert("RGB") if b else None
                except Exception:
                    images[a] = None
            for p in chunk:
                if images.get(p["asin"]) is None:
                    no_img += 1
                    fh.write(json.dumps({"asin": p["asin"], "json": None, "raw": "NO_IMAGE"}) + "\n")
            todo = [p for p in chunk if images.get(p["asin"]) is not None]
            for i in range(0, len(todo), BATCH):
                part = todo[i:i + BATCH]
                for p, a in zip(part, run_safe(part, images)):
                    j = parse(a)
                    ok += j is not None
                    n += 1
                    rec = {"asin": p["asin"], "json": j}
                    if j is None:
                        rec["raw"] = a[:500]
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            per = (time.time() - t_run) / max(n, 1)
            print(f"gpu{gpu}: {n + no_img}/{len(items)} parsed {ok} no-image {no_img} {per:.2f}s each", flush=True)
    stats = {"gpu": gpu, "assigned": len(items), "read": n, "valid_json": ok, "no_image": no_img,
             "seconds_per_product": round((time.time() - t_run) / max(n, 1), 3),
             "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
    with open(os.path.join(OUT, f"stats_{RUN}_w{gpu}.json"), "w") as fh:
        json.dump(stats, fh)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    items = load_items()
    print(f"{len(items)} products to read, {len(DONE)} already done", flush=True)
    if DRY:
        with ThreadPoolExecutor(16) as ex:
            got = dict(ex.map(fetch, items[:20]))
        print(f"images: {sum(v is not None for v in got.values())} of {len(got)}")
        print(prompt(items[0]))
        sys.exit(0)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.57", "accelerate", "pillow"],
                   check=False)
    n_gpu = max(1, subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU "))

    def start(g):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(g)
        worker(g, n_gpu)

    import multiprocessing as mp
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=start, args=(g,)) for g in range(n_gpu)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    print(f"workers exited {[p.exitcode for p in procs]} after {(time.time() - T0) / 3600:.2f} h", flush=True)
