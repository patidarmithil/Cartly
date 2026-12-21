"""Build one kernel that trains en-base and ml-base at the same time, one on each T4 (step 5.4).

Usage: python -I -X utf8 s54_build_pair.py <build dir> <kaggle username>
       (run s54_build.py for en-base and ml-base first: this wraps the two kernel scripts it wrote.)

Used when two separate GPU kernels sit in Kaggle's queue: one session, one queue place. Each model trains on a single T4
(grad accumulation 8, same effective batch 64), so each is slower than with both GPUs, but they run side by side.
Output: /kaggle/working/en-base/ and /kaggle/working/ml-base/, as in the single kernels.
"""
import sys, os, json, base64, gzip

build, user = sys.argv[1:3]
parts = {}
for c in ("en-base", "ml-base"):
    code = open(os.path.join(build, f"kernel-{c}", "s54_laya_train.py"), encoding="utf-8").read()
    parts[c] = base64.b64encode(gzip.compress(code.encode())).decode()
launcher = f'''import os, sys, subprocess, base64, gzip, time
PARTS = {json.dumps(parts)}
procs = []
for gpu, name in enumerate(("en-base", "ml-base")):
    path = f"/kaggle/working/run_{{name}}.py"
    open(path, "wb").write(gzip.decompress(base64.b64decode(PARTS[name])))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), ONE_GPU="1")
    log = open(f"/kaggle/working/{{name}}.log", "w")
    procs.append((name, subprocess.Popen([sys.executable, path], env=env, stdout=log, stderr=subprocess.STDOUT)))
while any(p.poll() is None for _, p in procs):
    time.sleep(60)
    for name, _ in procs:
        tail = open(f"/kaggle/working/{{name}}.log", errors="replace").read().strip().splitlines()[-1:]
        print(name, tail, flush=True)
print("exit codes", [(n, p.returncode) for n, p in procs])
'''
kern = os.path.join(build, "kernel-pair")
os.makedirs(kern, exist_ok=True)
open(os.path.join(kern, "s54_pair.py"), "w", encoding="utf-8").write(launcher)
slug = "cartly-s54-pair"
meta = {"id": f"{user}/{slug}", "title": slug, "code_file": "s54_pair.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{user}/cartly-laya-data"], "competition_sources": [], "kernel_sources": []}
json.dump(meta, open(os.path.join(kern, "kernel-metadata.json"), "w"), indent=1)
print(f"kernel {slug}: {len(launcher) // 1024} KB")
