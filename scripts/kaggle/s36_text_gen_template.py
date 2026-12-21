"""Step 3.6: descriptions for every non-book product and review summaries for books, with the teacher model
(Qwen3-4B-Instruct-2507) on Kaggle T4 x2. docs/03-offline-feature-pipeline.md, "S5 and S6".

Two tasks, each line of the input says which:
- desc: a three-sentence description from the title, the rule attributes, the vision tags and caption (step 3.4)
  and the text tags (step 3.5), told to use only those facts. Books keep their real descriptions and get none.
- review: for each book, a summary of its most helpful reviews (the 12 most helpful, cut to 300 characters each) as
  {pros, cons, aspects, best_for}. No other product has reviews, and inventing them would be fabrication.

Input: products.jsonl.gz from the private dataset built by scripts/kaggle/s36_build.py; the ASINs already done
(per task) are pasted in place of __DONE__. One worker per GPU; answers are appended to
/kaggle/working/gen_<run>_w<gpu>.jsonl as made, review batches first, and workers stop starting new batches after
TAG_BUDGET_S seconds.

Env: TAG_BUDGET_S (default 10.5 h), TAG_LIMIT (per task, for a test run), TAG_ONLY (one task), DRY_RUN=1 (prompts only).
"""
import os, sys, json, time, re, gzip, glob, base64, subprocess

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
RUN = "__RUN__"
DONE = set(json.loads(gzip.decompress(base64.b64decode("__DONE__")).decode()))  # "task:asin"
BUDGET_S = float(os.environ.get("TAG_BUDGET_S", 10.5 * 3600))
LIMIT = int(os.environ.get("TAG_LIMIT", 0))
ONLY = os.environ.get("TAG_ONLY", "")  # "review" or "desc" runs just that task (edit the default in the built file)
DRY = os.environ.get("DRY_RUN") == "1"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("gen_out")
T0 = time.time()
TASKS = {  # batch size, longest answer in tokens
    "review": (8, 300),
    "desc": (48, 110),
}


def prompt(p):
    if p["task"] == "desc":
        return ("You write product descriptions for an Indian shopping catalog.\n"
                f"Title: {p['title']}\nCategory: {p['group']} > {p['sub']}\nFacts: {p['facts']}\n\n"
                "Write two or three plain sentences describing this product for a shopper: what it is and its "
                "main features. Use only the title and facts above; if they say little, write two short sentences "
                "rather than adding anything. Do not invent uses, benefits, materials, sizes, numbers, ratings, "
                "prices, health claims or offers, and do not say who it suits unless the title or facts say so. "
                "No marketing hype, no exclamation marks. Return only the sentences.")
    reviews = "\n".join(f"- ({r['rating']}/5) {r['text']}" for r in p["reviews"])
    return ("You summarise reader reviews of a book for a shopping assistant.\n"
            f"Book: {p['title']}" + (f" by {p['author']}" if p.get("author") else "") + "\n"
            f"Reviews:\n{reviews}\n\n"
            "Return only a JSON object with these keys, using only what the reviews say:\n{\n"
            '  "pros": list of up to 4 points readers liked, each under 10 words,\n'
            '  "cons": list of up to 3 points readers disliked, each under 10 words ([] if none),\n'
            '  "aspects": object scoring 1.0 to 5.0 only the aspects the reviews discuss, from: story, writing, '
            'characters, pace, depth, practicality, value, print quality,\n'
            '  "best_for": list of up to 3 short kinds of reader it suits\n}')


def parse(task, text):
    if task == "desc":
        t = " ".join(text.split()).strip().strip('"')
        return {"description": t} if 40 <= len(t) <= 900 and not t.startswith("ERROR") else None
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
    items = [p for p in items if f"{p['task']}:{p['asin']}" not in DONE and (not ONLY or p["task"] == ONLY)]
    items.sort(key=lambda p: len(prompt(p)))  # similar lengths batch together with less padding
    if LIMIT:  # a test run takes a spread of each task
        items = [x for t in TASKS for same in [[p for p in items if p["task"] == t]]
                 for x in same[::max(1, len(same) // LIMIT)][:LIMIT]]
    return items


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
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=TASKS[part[0]["task"]][1], do_sample=False)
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

    batches = []
    for task, (size, _) in TASKS.items():  # reviews first: few, and the more valuable per product
        same = [p for p in items if p["task"] == task]
        batches += [same[i:i + size] for i in range(0, len(same), size)]
    n = ok = 0
    t_run = time.time()
    task_s = {t: 0.0 for t in TASKS}
    task_n = {t: 0 for t in TASKS}
    with open(os.path.join(OUT, f"gen_{RUN}_w{gpu}.jsonl"), "a", encoding="utf-8") as fh:
        for b, part in enumerate(batches):
            if time.time() - T0 > BUDGET_S:
                break
            t_b = time.time()
            answers = run_safe(part)
            task_s[part[0]["task"]] += time.time() - t_b
            task_n[part[0]["task"]] += len(part)
            for p, a in zip(part, answers):
                j = parse(p["task"], a)
                ok += j is not None
                n += 1
                rec = {"asin": p["asin"], "task": p["task"], "json": j}
                if j is None:
                    rec["raw"] = a[:600]
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if b % 20 == 0:
                per = (time.time() - t_run) / max(n, 1)
                print(f"gpu{gpu}: {n}/{len(items)} ok {ok} ({part[0]['task']}) {per:.3f}s each", flush=True)
    stats = {"gpu": gpu, "assigned": len(items), "done": n, "valid": ok,
             "seconds_per_item": round((time.time() - t_run) / max(n, 1), 3),
             "seconds_per_item_by_task": {t: round(task_s[t] / task_n[t], 3) for t in TASKS if task_n[t]},
             "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
    with open(os.path.join(OUT, f"stats_{RUN}_w{gpu}.json"), "w") as fh:
        json.dump(stats, fh)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    items = load_items()
    print(f"{len(items)} items to do ({ {t: sum(p['task'] == t for p in items) for t in TASKS} }), "
          f"{len(DONE)} already done", flush=True)
    if DRY:
        for t in TASKS:
            p = next((p for p in items if p["task"] == t), None)
            if p:
                print(prompt(p)[:3000], "\n---")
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
