"""Build the kernel (and the base-checkpoint dataset) for step 5.5's one-pass Laya heads.

Usage: python -I -X utf8 s55_build.py <build dir> <kaggle username> [pilot]

- <build dir>/mlbase: the step 5.4 ml-base checkpoint (models/laya/ml-base: model.safetensors, encoder/, tokenizer/,
  rl_agent_config.json) with its dataset metadata, for `kaggle datasets create -p` (private): cartly-laya-mlbase.
- <build dir>/kernel-heads[-pilot]: the script with questions.py, laya_metrics.py and laya_heads.py pasted in, plus
  kernel-metadata.json. `pilot` trains on 300 rows for one epoch and has its own slug.
The training data is the existing dataset cartly-laya-data (step 5.4).
"""
import sys, os, json, shutil

build, user = sys.argv[1:3]
pilot = len(sys.argv) > 3 and sys.argv[3] == "pilot"
here = os.path.dirname(os.path.abspath(__file__))
root = os.path.abspath(os.path.join(here, "..", ".."))

base = os.path.join(build, "mlbase")
src = os.path.join(root, "models", "laya", "ml-base")
if not os.path.exists(os.path.join(base, "model.safetensors")):
    os.makedirs(base, exist_ok=True)
    shutil.copy(os.path.join(src, "model.safetensors"), base)
    shutil.copy(os.path.join(src, "rl_agent_config.json"), base)
    for d in ("encoder", "tokenizer"):
        shutil.copytree(os.path.join(src, d), os.path.join(base, d), dirs_exist_ok=True)
bslug = "cartly-laya-mlbase"
with open(os.path.join(base, "dataset-metadata.json"), "w") as fh:
    json.dump({"title": bslug, "id": f"{user}/{bslug}", "licenses": [{"name": "other"}]}, fh, indent=1)


def body(path):
    return open(os.path.join(root, path), encoding="utf-8").read()


questions = body("backend/app/understand/questions.py")
heads = body("backend/app/understand/laya_heads.py")
metrics = body("eval/laya_metrics.py")
cfg = dict(epochs=1 if pilot else 8, train_limit=300 if pilot else 0, budget_s=int(1.5 * 3600) if pilot else int(5 * 3600),
           batch=32, enc_lr=3e-5, head_lr=1e-3)
run = "heads" + ("-pilot" if pilot else "")
code = body("scripts/kaggle/s55_heads_train_template.py")
code = (code.replace("__CFG__", json.dumps(cfg)).replace("__RUN__", run).replace("__QUESTIONS__", questions)
        .replace("__METRICS__", metrics).replace("__HEADS__", heads))
kern = os.path.join(build, f"kernel-{run}")
os.makedirs(kern, exist_ok=True)
with open(os.path.join(kern, "s55_heads_train.py"), "w", encoding="utf-8") as fh:
    fh.write(code)
kslug = f"cartly-s55-{run}"
meta = {"id": f"{user}/{kslug}", "title": kslug, "code_file": "s55_heads_train.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{user}/cartly-laya-data", f"{user}/{bslug}"],
        "competition_sources": [], "kernel_sources": []}
with open(os.path.join(kern, "kernel-metadata.json"), "w") as fh:
    json.dump(meta, fh, indent=1)
print(f"kernel {kslug} ({len(code) // 1024} KB), epochs {cfg['epochs']}, train rows {cfg['train_limit'] or 'all'}; "
      f"base dataset {base}")
