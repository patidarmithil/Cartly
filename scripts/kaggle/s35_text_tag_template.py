"""Step 3.5: text tagging of every product with the teacher model (Qwen3-4B-Instruct-2507), on Kaggle T4 x2.

What each product gets depends on its image role (docs/03-offline-feature-pipeline.md, "The image is optional"):
- visual (clothing, footwear, bags, jewellery, ...): best_for
- supporting (electronics, home, beauty, ...): best_for, topics
- minimal (books, grocery, digital): topics, audience, and a caption written from text, since the vision step skips them
The model sees only the title, the group, the rule attributes and, for books, the description and feature bullets,
and is told to return an empty list when unsure.

Input: products.jsonl.gz from the private dataset built by scripts/kaggle/s35_build.py. The build script pastes
the ASINs already tagged in place of __DONE__, so a second run carries on where the first stopped. One worker per
GPU, every second product each; answers are appended to /kaggle/working/text_<run>_w<gpu>.jsonl as they are made,
and workers stop starting new batches after TAG_BUDGET_S seconds.

Env: TAG_BUDGET_S (default 10.5 h), TAG_BATCH (32), TAG_LIMIT (for a test run), DRY_RUN=1 (prompts only).
"""
import os, sys, json, time, re, gzip, glob, base64, subprocess

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
RUN = "__RUN__"
DONE = set(json.loads(gzip.decompress(base64.b64decode("__DONE__")).decode()))
BUDGET_S = float(os.environ.get("TAG_BUDGET_S", 10.5 * 3600))
BATCH = int(os.environ.get("TAG_BATCH", 32))
LIMIT = int(os.environ.get("TAG_LIMIT", 0))
DRY = os.environ.get("DRY_RUN") == "1"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("text_out")
T0 = time.time()

BEST_FOR = ("best_for: list of 1 to 3 short uses, activities, occasions or kinds of user this exact product suits, "
            "lower case and specific to it (a pair of running shoes suits \"running\", a silk saree \"weddings\"); "
            "never \"gifting\" unless the title says gift, never vague tags like \"daily use\"; [] if unsure")
TOPICS = "topics: list of 1 to 3 short subjects it is about or deals with, lower case (e.g. \"home cleaning\", \"photography\", \"skin care\"); [] if unsure"
TOPICS_BOOK = "topics: list of 1 to 4 short subjects the book is about, lower case (e.g. \"personal finance\", \"indian history\", \"romance\", \"upsc preparation\")"
TOPICS_FOOD = "topics: list of 1 to 3 short food kinds or uses, lower case (e.g. \"breakfast cereal\", \"healthy snack\", \"indian spices\", \"protein supplement\")"
TOPICS_DIGITAL = "topics: list of 1 to 3 short subjects, lower case (e.g. \"gaming\", \"antivirus\", \"shopping gift card\", \"office software\")"
AUDIENCE = "audience: one short phrase for who it is for, lower case (an age band, beginner or advanced, an exam, a profession, \"general\" if anyone)"
CAPTION = ("caption: one plain sentence under 25 words saying what the product is, using only the facts given; "
           "no price, no health claims")


def fields(p):
    if p["role"] == "visual":
        return [BEST_FOR]
    if p["role"] == "supporting":
        return [BEST_FOR, TOPICS]
    topics = {"books": TOPICS_BOOK, "grocery": TOPICS_FOOD}.get(p["group"], TOPICS_DIGITAL)
    return [topics, AUDIENCE, CAPTION]


def prompt(p):
    facts = [f"Title: {p['title']}", f"Category: {p['group']} > {p['sub']}"]
    if p.get("attrs"):
        facts.append(f"Known facts: {p['attrs']}")
    if p.get("author"):
        facts.append(f"Author: {p['author']}")
    if p.get("desc"):
        facts.append(f"Description: {p['desc']}")
    keys = "\n".join(f"  {f}" for f in fields(p))
    return ("You write search tags for an Indian shopping catalog. Use only the facts below; do not invent details.\n"
            + "\n".join(facts) + f"\n\nReturn only a JSON object with these keys:\n{{\n{keys}\n}}")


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
        sys.exit("products file not found; /kaggle/input holds: " +
                 repr([os.path.join(d, f) for d, _, fs in os.walk("/kaggle/input") for f in fs][:50]))
    opener = gzip.open if hits[0].endswith(".gz") else open
    with opener(hits[0], "rt", encoding="utf-8") as fh:
        items = [json.loads(l) for l in fh]
    items = [p for p in items if p["asin"] not in DONE]
    # similar prompt lengths batch together with less padding
    items.sort(key=lambda p: (p["role"], len(prompt(p))))
    return items[::max(1, len(items) // LIMIT)][:LIMIT] if LIMIT else items  # a test run takes a spread of all roles


def worker(gpu, n_workers):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    items = load_items()[gpu::n_workers]
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map={"": 0}).eval()

    def run(part):
        texts = [tok.apply_chat_template([{"role": "user", "content": prompt(p)}], tokenize=False,
                                         add_generation_prompt=True) for p in part]
        inputs = tok(texts, return_tensors="pt", padding=True).to(model.device)
        longest = 140 if part[0]["role"] == "minimal" else 70
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=longest, do_sample=False)
        return tok.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def run_safe(part):  # on out-of-memory, halve the batch instead of losing it
        try:
            return run(part)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(part) == 1:
                return ["ERROR out of memory"]
            h = len(part) // 2
            return run_safe(part[:h]) + run_safe(part[h:])
        except Exception as e:
            return [f"ERROR {e!r}"[:300]] * len(part)

    batches = []  # one role per batch, so the token limit fits all of it
    for role in ("visual", "supporting", "minimal"):
        same = [p for p in items if p["role"] == role]
        batches += [same[i:i + BATCH] for i in range(0, len(same), BATCH)]
    n = ok = 0
    t_run = time.time()
    with open(os.path.join(OUT, f"text_{RUN}_w{gpu}.jsonl"), "a", encoding="utf-8") as fh:
        for b, part in enumerate(batches):
            if time.time() - T0 > BUDGET_S:
                break
            for p, a in zip(part, run_safe(part)):
                j = parse(a)
                ok += j is not None
                n += 1
                rec = {"asin": p["asin"], "role": p["role"], "json": j}
                if j is None:
                    rec["raw"] = a[:500]
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if b % 20 == 0:
                per = (time.time() - t_run) / max(n, 1)
                print(f"gpu{gpu}: {n}/{len(items)} parsed {ok} {per:.3f}s each, "
                      f"{max(0, len(items) - n) * per / 3600:.1f}h left", flush=True)
    stats = {"gpu": gpu, "assigned": len(items), "tagged": n, "valid_json": ok,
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
        for role in ("visual", "supporting", "minimal"):
            p = next((p for p in items if p["role"] == role), None)
            if p:
                print(prompt(p), "\n---")
        sys.exit(0)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.57", "accelerate"], check=False)
    # count GPUs without touching CUDA here, so each forked worker can pick its own card before CUDA starts
    n_gpu = max(1, subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU "))

    def start(g):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(g)
        worker(g, n_gpu)

    import multiprocessing as mp
    procs = [mp.get_context("fork").Process(target=start, args=(g,)) for g in range(n_gpu)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    print(f"workers exited {[p.exitcode for p in procs]} after {(time.time() - T0) / 3600:.2f} h", flush=True)
