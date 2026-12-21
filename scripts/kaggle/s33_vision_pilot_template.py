"""Step 3.3: vision-model pilot on the 500 G5 products. Runs as a private Kaggle GPU script (T4 x2).

For each candidate model: download the product images, ask the model for the tag JSON of
docs/03-offline-feature-pipeline.md, and record the raw answer, whether it parsed, and the time taken.
Writes /kaggle/working/pilot_<model>.jsonl and pilot_summary.json. Accuracy is scored on the laptop
against the hand labels by scripts/catalog/s33_pilot_eval.py.

Built by scripts/kaggle/s33_build_kernel.py, which pastes the sample in place of __SAMPLE__.
Set DRY_RUN=1 in the environment to check image download and prompts without loading a model.
"""
import os, io, json, time, re, sys, subprocess, urllib.request
from concurrent.futures import ThreadPoolExecutor

SAMPLE = json.loads(r'''__SAMPLE__''')
MODELS = os.environ.get("PILOT_MODELS", "Qwen/Qwen3-VL-4B-Instruct,Qwen/Qwen3.5-4B,Qwen/Qwen3-VL-8B-Instruct").split(",")
BUDGET_S = float(os.environ.get("PILOT_BUDGET_S", 3 * 3600))  # stop starting new models after this much time
LIMIT = int(os.environ.get("PILOT_LIMIT", len(SAMPLE)))
BATCH = int(os.environ.get("PILOT_BATCH", 8))
DRY = os.environ.get("DRY_RUN") == "1"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("pilot_out")
os.makedirs(OUT, exist_ok=True)
T0 = time.time()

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
MINIMAL = {"image_text": "the main readable text on the pack or cover, \"\" if none",
           "logo_brands": FULL["logo_brands"],
           "diet_marks": "list of diet marks visible on a food pack: veg, non-veg, vegan, sugar-free, gluten-free, organic; [] if none",
           "caption": FULL["caption"]}
SCHEMAS = {"visual": FULL, "supporting": SHORT, "minimal": MINIMAL}


def prompt(p):
    schema = SCHEMAS[p["role"]]
    keys = "\n".join(f'  "{k}": {v}' for k, v in schema.items())
    return (f"You tag product photos for a shopping catalog.\nProduct title: {p['title']}\nCategory: {p['group']} > {p['sub']}\n"
            f"Look at the image and return only a JSON object with these keys:\n{{\n{keys}\n}}\n"
            "Use only what the image shows; the title is context, not proof. No text outside the JSON.")


def fetch(p):
    try:
        req = urllib.request.Request(p["img_url"], headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return p["id"], r.read()
    except Exception as e:  # a missing image is recorded, not fatal
        return p["id"], None


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=False)


items = SAMPLE[:LIMIT]
with ThreadPoolExecutor(16) as ex:
    raw = dict(ex.map(fetch, items))
print(f"images: {sum(v is not None for v in raw.values())} of {len(items)} in {time.time() - T0:.0f}s", flush=True)
if DRY:
    for p in items[:3]:
        print(prompt(p), "\n---")
    sys.exit(0)

pip("transformers>=4.57", "accelerate", "qwen-vl-utils", "pillow")
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

images = {}
for k, b in raw.items():
    if b:
        try:
            images[k] = Image.open(io.BytesIO(b)).convert("RGB")
        except Exception:
            pass

summary = {"gpus": torch.cuda.device_count(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "images": len(images), "models": {}}
for name in MODELS:
    if time.time() - T0 > BUDGET_S:
        summary["models"][name] = {"skipped": "time budget used"}
        continue
    tag = name.split("/")[-1]
    t_load = time.time()
    try:
        proc = AutoProcessor.from_pretrained(name)
        proc.tokenizer.padding_side = "left"
        big = "8B" in name or "9B" in name
        # spread a big model evenly over both T4s and leave room for activations
        mem = {i: "11GiB" for i in range(torch.cuda.device_count())} if big else None
        model = AutoModelForImageTextToText.from_pretrained(name, torch_dtype=torch.float16, device_map="auto",
                                                            max_memory=mem)
        model.eval()
    except Exception as e:
        summary["models"][name] = {"error": f"load failed: {e!r}"[:500]}
        print(name, "load failed", e, flush=True)
        continue
    load_s = time.time() - t_load
    todo = [p for p in items if p["id"] in images]
    batch = max(1, BATCH // 4) if big else BATCH
    ok = n = 0
    t_run = time.time()
    with open(os.path.join(OUT, f"pilot_{tag}.jsonl"), "w", encoding="utf-8") as fh:
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            msgs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt(p)}]}] for p in chunk]
            try:  # Qwen3.5 thinks before answering unless told not to; the answer must be the JSON alone
                texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                         for m in msgs]
            except TypeError:
                texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
            texts = [t.replace("<think>\n\n</think>\n\n", "") for t in texts]
            t_b = time.time()
            try:
                inputs = proc(text=texts, images=[[images[p["id"]]] for p in chunk], return_tensors="pt", padding=True).to(model.device)
                with torch.inference_mode():
                    out = model.generate(**inputs, max_new_tokens=320, do_sample=False)
                answers = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            except Exception as e:
                answers = [f"ERROR {e!r}"[:300]] * len(chunk)
            dt = (time.time() - t_b) / len(chunk)
            for p, a in zip(chunk, answers):
                a = re.sub(r"<think>.*?</think>", "", a, flags=re.S).strip()
                j = parse(a)
                ok += j is not None
                n += 1
                fh.write(json.dumps({"id": p["id"], "asin": p["asin"], "role": p["role"], "raw": a, "json": j,
                                     "seconds": round(dt, 3)}, ensure_ascii=False) + "\n")
            print(f"{tag}: {n}/{len(todo)} parsed {ok} at {(time.time() - t_run) / n:.2f}s each", flush=True)
            if time.time() - T0 > BUDGET_S + 1800:  # hard stop half an hour past the budget
                break
    per = (time.time() - t_run) / max(n, 1)
    summary["models"][name] = {"load_s": round(load_s), "done": n, "valid_json": round(ok / max(n, 1), 4),
                               "seconds_per_product": round(per, 3),
                               "gpu_hours_for_80k_one_gpu": round(per * 80000 / 3600, 1),
                               "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
    print(json.dumps(summary["models"][name]), flush=True)
    del model
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

summary["total_minutes"] = round((time.time() - T0) / 60, 1)
with open(os.path.join(OUT, "pilot_summary.json"), "w") as fh:
    json.dump(summary, fh, indent=1)
print(json.dumps(summary, indent=1))
