# 08 — Running Locally and Distribution

Cartly is not hosted. It runs on the user's own computer, and anyone can run it from the public GitHub repository with the setup instructions. The trained models live in a public Hugging Face model repository and the catalog lives in a public Kaggle dataset. A setup script downloads both.

**Why (2026-10-27).** Every free host was tried and failed: Oracle declined the debit card, and free Hugging Face Spaces now need a PRO subscription (402 on repository create). A paid VPS breaks the ₹0 budget. Running locally keeps the budget at ₹0, keeps every invariant in [01](01-architecture.md), and removes a whole phase of server work. The cost is that there is no public link: the showcase is the repository, the README, the benchmark report and a demo recording.

## Three places, one codebase

| | The user's machine | Offline GPU jobs | Distribution |
|---|--------------------|------------------|--------------|
| Machine | Any laptop or desktop. Reference machine: i5-12500H, 16 GB, Windows 11, no GPU | Kaggle notebooks with free T4 GPUs | Hugging Face Hub, Kaggle, GitHub |
| Purpose | Runs the whole app: API, Laya, encoders, Qwen, Qdrant, the web page | Tagging, embeddings, fine-tuning | Holds code, weights and data for anyone to download |
| Catalog | Full 100k, or the 10k lite subset on small machines | Full 100k | Full 100k and lite 10k |
| CPU type | x86-64 first; Apple Silicon and Linux best effort | — | — |
| Cost | ₹0 | ₹0 | ₹0 |

## What gets published

| Where | Repository | Holds | Visibility |
|-------|------------|-------|------------|
| GitHub | `cartly` (name set at release) | All code, configs, eval scripts, the README with setup instructions | Public at release |
| Hugging Face model repo | [`mithil77/cartly-models`](https://huggingface.co/mithil77/cartly-models) *(public since 2026-10-28)* | Shipped weights only: Laya heads ONNX with temperatures, text encoder ONNX (8-bit), SigLIP2 text and image ONNX, tokenizers, a manifest with checksums, a model card | Public at release |
| Kaggle dataset | [`mithilpatidar/cartly-catalog`](https://www.kaggle.com/datasets/mithilpatidar/cartly-catalog) *(public since 2026-10-28)* | `catalog.parquet`, `catalog.sqlite`, text and image vectors (or a Qdrant snapshot), category stats, the lite subset, a manifest with checksums, a dataset card | Public at release |
| Upstream Hugging Face repos | `unsloth/*-GGUF` | The chosen Qwen GGUF. Downloaded from upstream at a pinned revision, not re-hosted | Already public |
| llama.cpp releases | `ggml-org/llama.cpp` on GitHub | The prebuilt `llama-server` for the user's platform, at a pinned build tag | Already public |

The existing private repositories stay as they are and are not the release: `mithil77/cartly-artifacts` (offline-plane artifacts), `mithil77/cartly-laya` (full training checkpoints), and the Kaggle training datasets (`mithilpatidar/cartly-laya-data` and others). The release repositories carry only what the running app needs.

**Licence check before anything goes public** (a Phase 9 gate). The catalog is derived from Kaggle datasets that each carry their own licence, and the product fields come from Amazon listings. Laya, SigLIP2, Qwen3-Embedding and Qwen each have a model licence. Every published file must be allowed by its source's licence. If the catalog cannot be republished, the Kaggle dataset holds only what is allowed, and the setup script rebuilds the rest from the original source datasets with the pipeline in [03](03-offline-feature-pipeline.md), which is slower but legal.

## Setup, as the user sees it

The README walks through these steps. The target is that a stranger with no help gets from a fresh clone to a working search page.

1. **Requirements.** Python (pinned version), Git, and Docker Desktop for Qdrant. About 6 GB free disk for the full catalog, about 2 GB for lite. RAM figures come from Phase 1 measurements *(estimate: 8 GB total RAM for lite, 16 GB for full)*.
2. **Clone and install.** `git clone`, create a virtual environment, `pip install -r requirements.txt` (exact pins).
3. **Download.** `python scripts/setup.py --profile full` (or `lite`). It downloads the weights from the Hugging Face model repo, the catalog from the Kaggle dataset, the Qwen GGUF and the `llama-server` binary for the platform, verifies every checksum against the manifests, and restores Qdrant. It is resumable: a broken download restarts where it stopped.
4. **Start.** `python scripts/start.py`. It starts Qdrant (`docker compose up -d`), starts `llama-server` at below-normal priority, starts the API, warms the models, and opens `http://127.0.0.1:8000` in the browser.
5. **Check.** `python scripts/doctor.py` reports what is running, model load times, memory used, and a 10-query smoke test. This is also what a user runs before filing an issue.

Kaggle downloads of a public dataset may still ask for a Kaggle API token. Phase 9 checks this; if a token is needed, the README explains where to put it, and the setup script prints the exact step when it is missing. Hugging Face public downloads need no token.

## Services on the user's machine

| Process | Role | Listens on |
|---------|------|-----------|
| `api` | FastAPI. Hosts Laya, both encoders, the ranker, session state and the static web page in one process | `127.0.0.1:8000` |
| `llama-server` | llama.cpp with the chosen Qwen | `127.0.0.1:8081`, never exposed |
| `qdrant` | Vector search, in Docker | `127.0.0.1:6333`, never exposed |
| Local database | SQLite file for conversations, preferences and feedback | A file, not a service |

Everything binds to `127.0.0.1` by default. Nothing is reachable from the network unless the user changes the setting on purpose.

**Without Docker.** Qdrant also publishes native binaries. Phase 9 decides whether the no-Docker path is a supported option in `start.py` or a README note.

### Memory budget

*Estimates until Phase 1 measures them on the reference laptop.* The laptop shows about 5 GB free in normal use beside a browser and an editor.

| Item | Full profile | Lite profile |
|------|--------------|--------------|
| Qdrant (8-bit vectors in RAM) | 0.8 GB | 0.1 GB |
| API process base and caches | 0.4 GB | 0.3 GB |
| Laya heads (ONNX) | 0.6 GB | 0.6 GB |
| Text encoder (8-bit ONNX) | 0.7 GB | 0.7 GB |
| SigLIP2 text encoder | 0.5 GB | 0.5 GB |
| Qwen GGUF with context (0.6B–1.7B at 4-bit) | 0.6–1.6 GB | 0.6 GB |
| Catalog file cache | 0.3 GB | 0.05 GB |
| Docker Desktop and WSL2 overhead (Windows) | 1.0 GB | 1.0 GB |
| **Total** | **4.9–5.9 GB** | **3.9 GB** |

The release target is in [09](09-evaluation-and-phases.md). If the full profile does not fit beside a browser on the reference laptop, the README recommends lite for 8 GB machines and the full profile for 16 GB ones.

### Threads

The laptop has 16 threads, but the user is also running a browser. Thread counts are config, not code. The default is 4 threads for the encoders and Laya, 4 for Qwen, set in `config/settings.yaml`. Phase 1 measures 2 and 4 threads and the README quotes both, so a user on a weaker machine knows what to expect.

## Offline GPU jobs

Covered in [03](03-offline-feature-pipeline.md). Nothing changes here:

- Notebooks read from and write to private Hugging Face Hub repositories, so nothing depends on a Kaggle session staying alive.
- Each notebook is resumable from its last finished batch.
- The final products are versioned artifacts. The release step in Phase 9 copies the subset the app needs into the public model repo and the public Kaggle dataset.

## Accounts and memory

There is no login. Cartly runs for one person on their own machine.

| Need | Solution |
|------|----------|
| Remembering conversations | Saved in the local SQLite file, `data/app/cartly.db` |
| Preferences and feedback | Same file. Thumbs up and down stay on the user's machine |
| Privacy | Nothing leaves the machine at request time. The only outside calls are the setup downloads |
| Clearing history | A button in the interface, and deleting the file |

Session state is still read from API memory. Writes to SQLite happen after the response has been streamed, as before, so invariant 3 in [01](01-architecture.md) holds.

**Dropped with hosting:** Supabase, Google sign-in, anonymous session cookies, row-level security and history merge on login. If Cartly is ever hosted, these come back as a separate phase.

## CI

| Stage | What runs |
|-------|-----------|
| On every push | Lint, unit tests, and a retrieval smoke test against a tiny fixture catalog (GitHub Actions, free for public repositories) |
| Before a release | The fresh-clone test in Phase 9: an empty folder, a new virtual environment, only the README, ending in a working search page |

There is no deploy step. A release is a git tag plus new versions of the model repo and the Kaggle dataset, with matching manifest versions.

## Watching it

| Signal | How |
|--------|-----|
| Is it fast | One structured log line per request with per-step timings. `scripts/doctor.py` and the benchmark script produce the median and 95th percentile |
| Is it right | Thumbs up and down on results, stored locally |
| Is it healthy | `/healthz` on the API, memory per process in `doctor.py` |
| Other people's machines | `scripts/bench/machine_bench.py` writes a small JSON a user can attach to an issue |

## Versioning

| Layer | Pinned by |
|-------|-----------|
| Code | Git tag |
| Weights | Model repo revision, named in `config/settings.yaml` and checked against the manifest |
| Catalog | Kaggle dataset version, named in `config/settings.yaml` and checked against the manifest |
| Qwen GGUF | Upstream repo revision SHA |
| llama.cpp | Release build tag |
| Qdrant | Docker image tag |
| Python packages | Exact pins in `requirements.txt` |

A code version refuses to start against a manifest version it does not know, with a clear message to rerun setup.

## Security basics

- No secrets in the repository. A Kaggle token, if needed, lives in the user's own Kaggle config file.
- All services bind to `127.0.0.1`.
- Qdrant has an API key set even though it is local. llama.cpp's port is never exposed.
- Per-session caps on turns per minute stay, so a stuck browser tab cannot loop forever.
- Maximum message length. Longer input is cut and the user is told.
- Image uploads: 2 MB cap, type checked, resized, never written to disk.
- Product text is treated as data when shown to Qwen, and Qwen has no tools to misuse.
- Setup downloads are verified by checksum before use.
- The full list of guardrails is in [12](12-guardrails.md).

## Cost summary

| Service | Free tier used for | Watch for |
|---------|--------------------|-----------|
| Kaggle | GPU hours for offline jobs, public catalog dataset | Weekly GPU quota, dataset size limits |
| Hugging Face Hub | Private offline artifacts, public model repo | Repository size; keep private repos private |
| GitHub | Code, CI | Action minutes, ample for a public repository |
| The user's machine | Everything at run time | RAM beside a browser |
| **Total** | | **₹0** |
