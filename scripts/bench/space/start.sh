#!/bin/bash
# Runs inside the HF Space: report the machine, build llama-server on this CPU, fetch the Qwen GGUFs, run the bench.
set -x
cd /app
nproc
cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max 2>/dev/null
free -g
lscpu | head -25

LL=/tmp/llama.cpp
git clone --depth 1 --branch b11516 https://github.com/ggml-org/llama.cpp $LL
cmake -S $LL -B $LL/build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build $LL/build --target llama-server -j "$(nproc)"
export LLAMA_SERVER_BIN=$LL/build/bin/llama-server

python - <<'EOF'
from huggingface_hub import hf_hub_download
import yaml
c = yaml.safe_load(open("config/settings.yaml"))["qwen"]
for k, m in c["candidates"].items():
    print(k, hf_hub_download(m["repo"], m["file"], local_dir="models/qwen"), flush=True)
EOF

python -X utf8 scripts/bench/machine_bench.py --machine hf-cpu-basic --prompts 5
echo BENCH_DONE
