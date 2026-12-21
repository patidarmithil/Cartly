"""Step 3.4: vision tagging of every product whose image role is visual or supporting (about 88k).
Runs as a private Kaggle GPU script on T4 x2, with Qwen3-VL-4B-Instruct (chosen in step 3.3).

Input: products.jsonl.gz from the private dataset built by scripts/kaggle/s34_build.py, one product per line
(asin, title, group, sub, role, img_url). The build script pastes the ASINs already tagged by earlier runs in
place of __DONE__, so each run picks up where the last one stopped.

The main process starts one worker per GPU. Each worker takes every second product, downloads images a chunk
ahead of the model, and appends one line per product to /kaggle/working/tags_<run>_w<gpu>.jsonl. Workers stop
starting new chunks after TAG_BUDGET_S seconds, so the run ends inside Kaggle's 12-hour cap and its output is
saved. The prompts and schemas are the ones scored in the pilot (s33_vision_pilot_template.py).

Env: TAG_BUDGET_S (default 10.5 h), TAG_BATCH (16), TAG_LIMIT (for a test run), DRY_RUN=1 (download and prompt only).
"""
import os, io, sys, json, time, re, gzip, glob, base64, subprocess, urllib.request
from concurrent.futures import ThreadPoolExecutor

MODEL = "Qwen/Qwen3-VL-4B-Instruct"
RUN = "__RUN__"
DONE = set(json.loads(gzip.decompress(base64.b64decode("__DONE__")).decode()))
BUDGET_S = float(os.environ.get("TAG_BUDGET_S", 10.5 * 3600))
BATCH = int(os.environ.get("TAG_BATCH", 16))
LIMIT = int(os.environ.get("TAG_LIMIT", 0))
DRY = os.environ.get("DRY_RUN") == "1"
CHUNK = 256
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("tag_out")
T0 = float(os.environ.get("TAG_T0", time.time()))

COLOURS = ["black", "white", "cream", "grey", "silver", "red", "maroon", "pink", "peach", "orange", "yellow", "gold",
           "beige", "brown", "tan", "green", "olive", "teal", "sky blue", "blue", "navy", "purple", "lavender",
           "multicolour", "transparent"]
PATTERNS = ["solid", "striped", "checked", "floral", "printed", "graphic", "textured", "other", "not applicable"]
FULL = {"colors": f"list of up to 3 product colours, main first, only from: {', '.join(COLOURS)}",
        "pattern": f"one of: {', '.join(PATTERNS)}",
        "style": "list from: sporty, casual, formal, ethnic, party, minimal, vintage, streetwear, classic, cute",
        "occasion": "list from: daily, office, party, wedding, festive, sports, travel, lounge",
        "logo_brands": "list of brand names whose logo is visible on the product, lower case; [] if none",
        "image_text": "readable text printed on the product, \"\" if none",
        "graphic": "short description of any print or graphic, \"\" if none",
        "caption": "one sentence describing what is visible, under 25 words"}
SHORT = {k: FULL[k] for k in ("colors", "logo_brands", "image_text", "caption")}
SHORT["form"] = "the product's shape or form in a few words"
SCHEMAS = {"visual": FULL, "supporting": SHORT}


def prompt(p):
    keys = "\n".join(f'  "{k}": {v}' for k, v in SCHEMAS[p["role"]].items())
    return (f"You tag product photos for a shopping catalog.\nProduct title: {p['title']}\nCategory: {p['group']} > {p['sub']}\n"
            f"Look at the image and return only a JSON object with these keys:\n{{\n{keys}\n}}\n"
            "Use only what the image shows; the title is context, not proof. No text outside the JSON.")


def fetch(p):
    for attempt in range(2):
        try:
            req = urllib.request.Request(p["img_url"], headers={"User-Agent": "Mozilla/5.0"})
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
    # Kaggle may unpack the .gz when it mounts the dataset, so accept either form
    hits = [h for pat in ("products.jsonl.gz", "products.jsonl")
            for h in glob.glob(f"/kaggle/input/**/{pat}", recursive=True) + glob.glob(pat)]
    if not hits:
        sys.exit("products file not found; /kaggle/input holds: " +
                 repr([os.path.join(d, f) for d, _, fs in os.walk("/kaggle/input") for f in fs][:50]))
    opener = gzip.open if hits[0].endswith(".gz") else open
    with opener(hits[0], "rt", encoding="utf-8") as fh:
        items = [json.loads(l) for l in fh]
    items = [p for p in items if p["role"] in SCHEMAS and p["asin"] not in DONE]
    return items[:LIMIT] if LIMIT else items


def worker(gpu, n_workers):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText

    items = load_items()[gpu::n_workers]
    proc = AutoProcessor.from_pretrained(MODEL)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(MODEL, torch_dtype=torch.float16, device_map={"": 0}).eval()

    def run(chunk, images):
        msgs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt(p)}]}] for p in chunk]
        texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        inputs = proc(text=texts, images=[[images[p["asin"]]] for p in chunk], return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=320, do_sample=False)
        return proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def run_safe(chunk, images):  # on out-of-memory, halve the batch instead of losing it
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
    pool, ahead = ThreadPoolExecutor(24), ThreadPoolExecutor(1)  # ahead downloads the next chunk while the GPU works
    get = lambda c: dict(pool.map(fetch, c))
    nxt = ahead.submit(get, chunks[0]) if chunks else None
    n = ok = no_img = 0
    t_run = time.time()
    path = os.path.join(OUT, f"tags_{RUN}_w{gpu}.jsonl")
    with open(path, "a", encoding="utf-8") as fh:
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
                    fh.write(json.dumps({"asin": p["asin"], "role": p["role"], "json": None, "raw": "NO_IMAGE"}) + "\n")
            todo = [p for p in chunk if images.get(p["asin"]) is not None]
            for i in range(0, len(todo), BATCH):
                part = todo[i:i + BATCH]
                for p, a in zip(part, run_safe(part, images)):
                    j = parse(a)
                    ok += j is not None
                    n += 1
                    rec = {"asin": p["asin"], "role": p["role"], "json": j}
                    if j is None:
                        rec["raw"] = a[:500]
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            per = (time.time() - t_run) / max(n, 1)
            left = max(0, len(items) - (k + 1) * CHUNK) * per / 3600
            print(f"gpu{gpu}: {n + no_img}/{len(items)} parsed {ok} no-image {no_img} {per:.2f}s each, "
                  f"{left:.1f}h left at this pace", flush=True)
    stats = {"gpu": gpu, "assigned": len(items), "tagged": n, "valid_json": ok, "no_image": no_img,
             "seconds_per_product": round((time.time() - t_run) / max(n, 1), 3),
             "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
    with open(os.path.join(OUT, f"stats_{RUN}_w{gpu}.json"), "w") as fh:
        json.dump(stats, fh)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    items = load_items()
    print(f"{len(items)} products to tag, {len(DONE)} already done", flush=True)
    if DRY:
        with ThreadPoolExecutor(16) as ex:
            got = dict(ex.map(fetch, items[:40]))
        print(f"images: {sum(v is not None for v in got.values())} of {len(got)}")
        for p in items[:2]:
            print(prompt(p), "\n---")
        sys.exit(0)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.57", "accelerate", "pillow"],
                   check=False)
    # count GPUs without touching CUDA here, so each forked worker can pick its own card before CUDA starts
    gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU ")
    n_gpu = max(1, gpus)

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
