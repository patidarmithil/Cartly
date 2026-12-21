# Cartly — Handoff (shift.md)

Written 2026-10-15 for continuing this project from a different Claude account. A new account has none of the old chats or Claude memory, so everything needed to pick up the work is collected here. Read this first, then `progress.md`, then `docs/README.md`.

> **Changed 2026-10-27:** there is no hosting any more. Cartly runs locally from setup instructions, with weights on a public Hugging Face model repo and the catalog on a public Kaggle dataset. Oracle, Vercel, Supabase and login are cut. Where this file says otherwise, `docs/08-deployment.md` and `progress.md` win.

---

## 1. What Cartly is

An AI shopping assistant over a ~100,000-product Amazon India catalog. The user types (later also speaks or uploads a photo) what they want, and gets ranked product cards with ₹ prices, an Amazon link and a short grounded explanation.

Planned stack (full detail in `docs/01-architecture.md`):

- **Frontend:** React chat-style UI (design ideas in `docs/10-frontend-experience-ideas.md`, chosen last).
- **API:** FastAPI, server-sent events for staged responses, anonymous sessions plus optional Supabase login.
- **Laya:** small fine-tuned decision model. Classifies intent, fills a structured query plan, routes. Session memory lives in code (last query plan, shown products), not in the model.
- **Retrieval:** Qdrant hybrid search. Three lists (text vectors, image vectors, BM25 keywords), weighted fusion, then a feature ranker with variety, relaxation and match reasons. Per-group behaviour comes from `config/category_profiles.yaml`.
- **Qwen:** small self-hosted language model (0.6B–1.7B, size picked by benchmark) through llama.cpp. Writes the explanation and comparisons from a facts block only.
- **Guardrails:** on-topic only, no outside AI APIs at request time, rate limits, degradation levels (`docs/12-guardrails.md`).
- **Deployment target:** Oracle Always Free ARM VM (2 OCPU / 12 GB), Vercel, Supabase, Hugging Face Hub. Heavy compute on free Kaggle T4 GPUs.

Original idea note from the user: `read.md`. Name and tagline: "Cartly — Just ask. Find better." (`New Text Document.txt`). Logo: `Cartly Gradient Shopping Bag Logo.png`.

---

## 2. About the user (was in Claude memory, now here)

- Solo builder in India (IST), portfolio / resume project.
- Laptop: ASUS VivoBook K3502ZA, i5-12500H (12 cores / 16 threads), 16 GB RAM (about 5 GB free normally), **no GPU**, Windows 11. Can run local jobs 4–5 hours at a time.
- **Budget ₹0.** Free tiers only. Never propose paid services or anything needing a local GPU; send heavy compute to Kaggle.
- Latency is the main concern. 3–5 s for a full answer is fine if the wait is animated.
- Wants ₹ prices, India-relevant products, link out to Amazon.
- **Roadmaps are ordered phases with exit conditions, never days, weeks or dates.**
- Often uses caveman mode for chat. Files on disk stay in normal prose.
- Likes running independent work as parallel subagents (Opus for design-heavy, Sonnet for small tasks) to go fast, and short status lines in chat while long jobs run.

---

## 3. Accounts and logins

| Service | Account / handle | Notes |
|---|---|---|
| Kaggle | `mithilpatidar` | Token at `~/.kaggle/kaggle.json`. About 30 T4 GPU hours per week. Kernels are named `mithilpatidar/cartly-sNN-...` |
| Hugging Face | `mithil77` | Logged in with `hf auth login`. Private dataset `mithil77/cartly-artifacts` holds all Phase 3 outputs (16 files, 723 MB) |
| GitHub | `patidarmithil` (git user) | Repo not pushed anywhere yet |
| Oracle, Supabase, Vercel | not created yet | Phase 0.4 |

---

## 4. Where things stand

| # | Phase | Status | Exit condition |
|---|---|---|---|
| 0 | Foundations | partly done | `docker compose up` starts an empty API and Qdrant |
| 1 | Feasibility benchmarks | todo (encoder bench done early) | Qwen size chosen, Laya speed known, latency budget measured |
| 2 | Catalog | **done** | `catalog_base.parquet` with 100k rows plus data report |
| 3 | Offline enrichment | **done** | `catalog.parquet` complete, tagging targets met on G5 |
| 4 | Retrieval core | **mostly done, not yet recorded in progress.md** | Ablation rows 1–5 and 8 on G2, search under 100 ms |
| 5 | Decision layer (Laya) | todo | Laya targets met on G1, bilingual decision made |
| 6 | Language layer (Qwen) | todo | Faithfulness and format targets met on G4 |
| 7 | API, memory, accounts | todo | All 40 G3 scripts pass end to end |
| 8 | Evaluation and tuning | todo | Targets met or consciously revised |
| 9 | Production deployment | todo | A wiped VM is rebuilt by one script |
| 10 | Experience and showcase | todo | A stranger can use the link without help |

Order actually followed: Phase 2 first (downloads need nothing else), then 3, then 4. Phases 0 and 1 were mostly skipped and done only as far as Phase 4 needed.

### Phase 2 — Catalog (done 2026-10-14)

- Sources: **A** lokeshparab Amazon Products 2023 (551,585 rows, base catalog), **B** asaniczka Amazon India 1.5M (84% Hindi titles, used only to top up English rows), **D** indrajeet (tiny), **C** McAuley Amazon Reviews 2023 (books only, filtered on Kaggle, never downloaded whole: 376 GB).
- Decisions: English titles only; about 4,000 books from C with price optional ("see price on Amazon"); digital goods shrunk to about 600; the ASIN join to C dropped (about 1% match).
- 32% of A's image URLs had a dead `IMAGERENDERING` path segment; rewriting it fixes them.
- Output: `data/catalog/catalog_base.parquet`, 100,000 products in 18 groups, all with images (384 px copies in `data/images/384/`), 95,910 with ₹ price. Data report: `docs/13-data-report.md`. Lite 10k subset for development.

### Phase 3 — Offline enrichment (done 2026-10-15)

About 29 Kaggle T4 hours, ₹0.

- 3.1 rule attributes from titles (`s31_rules.py`), title-rule group fixes.
- 3.2 G5 audit set: 500 products labelled by five Claude subagents through `tools/label/index.html` (hand spot-check of ~30 still optional).
- 3.3 vision pilot: **Qwen3-VL-4B-Instruct** chosen over 8B and Qwen3.5-4B.
- 3.4 vision tagging: 88,253 of 88,400 products (colours, pattern, style, logos, image text, caption).
- 3.5 text tagging with Qwen3-4B-Instruct: `topics`, `audience`, `best_for`, captions; 99.76% valid.
- 3.6 descriptions for 96,000 products (94,969 pass the faithfulness check) and review summaries for 3,989 books.
- 3.7 scores (quality, popularity, value, discount, unit price) and vectors: text 100,000 × 512 (Qwen3-Embedding-0.6B), image 88,400 × 768 (SigLIP2 base). Neighbour check moved 1,587 products to the right group in total.
- 3.8 final `data/catalog/catalog.parquet` (100,000 rows, 70 columns), `catalog.sqlite`, `kw_text.parquet`, `manifest.json`, lite copies; pushed to the Hub.
- G5 results: colour 91.2% by family, logo precision 88.0%, book topics 96%, grocery diet precision 91.7%, valid JSON 99.8%, brand precision 93.1%. All targets met.

Full step logs, numbers and decisions: `progress.md` from "Phase 3 summary" down.

### Phase 4 — Retrieval core (built 2026-10-15 evening, needs recording)

Done in one session with parallel subagents. **`progress.md` still shows Phase 4 as todo; update it first thing.**

Built:

- Qdrant 1.19.1 in Docker (`deploy/docker-compose.yml`, named volume). Collections `products_lite` (10k) and `products` (100k), three vectors plus indexed payload.
- `config/settings.yaml` (profiles `lite` / `full`, chosen with `CARTLY_PROFILE`, default lite), `config/retrieval.yaml`.
- `backend/app/retrieve/`: `plan.py` (QueryPlan contract), `payload.py`, `sparse.py` (BM25 tokenizer), `ids.py`, `types.py`, `encoders.py` (Qwen3-Embedding query side with instruction prefix, SigLIP2 text side), `index_build.py`, `search.py` (lists, filters, fusion), `rank.py` (ranker, variety, reasons), `relax.py`, `profiles.py`, `engine.py`, `cli.py` (type a query plan, see results).
- Tests: `backend/tests/test_rank.py` (19 passed when written), `backend/tests/test_engine.py`. Not re-run while writing this handoff.
- G2 eval set: 2,000 known-item queries written by subagents, `data/eval/g2/g2.jsonl`, hold-out list `data/eval/g2/holdout_asins.json`.
- Eval scripts: `eval/ablation.py`, `eval/bench_encoders.py`, `eval/check_encoders.py`.

Results (`eval/ablation_g2.md`, raw in `data/eval/ablation_g2.json`; 100 G2 queries, no filters yet):

| # | Configuration | Recall@50 | nDCG@10 | Median ms |
|---|---|---|---|---|
| 1 | Keyword only | 0.950 | 0.728 | 8.8 |
| 2 | Text vectors only | 0.950 | 0.687 | 8.1 |
| 3 | Image vectors only | 0.700 | 0.347 | 12.9 |
| 4 | Text + keyword | 0.960 | **0.766** | 16.2 |
| 5 | Text + image + keyword | **0.970** | 0.726 | 15.2 |
| 8 | Row 5 + ranker and variety | 0.970 | 0.686 | 12.2 |

- Search (everything except query encoding) is 12–16 ms median with an in-process payload cache (509 MB, built in 5.8 s). Fetching payloads from Qdrant instead costs about 55 ms. The **under 100 ms exit condition is met** for search.
- **Big latency finding:** query encoding on CPU is slow. Qwen3-Embedding text query 672 ms at 2 threads, 360 ms at 8; SigLIP2 text 258 ms at 2 threads. Dynamic int8 quantisation breaks the text encoder (cosine 0.66 vs fp32), so it is not usable as is. Look at ONNX export / a smaller encoder in Phase 1.
- Row 8 (ranker) currently scores a bit below row 4/5 on nDCG; ranker weights are for Phase 8 tuning.
- Ablation ran on 100 of the 2,000 G2 queries; a full 2,000 run is possible (query vectors are cached in `data/eval/g2/qvec_*.npy`).

To close Phase 4: re-run tests, confirm `cli.py` works, maybe run the ablation on all 2,000, then fill the Phase 4 table and log in `progress.md`.

---

## 5. Next steps (suggested order)

1. Record Phase 4 in `progress.md` (status, numbers above, decisions).
2. Git: the folder was `git init`-ed but has **no commits**, and git refuses with "dubious ownership" because the D: drive records no owner. Fix once with `git config --global --add safe.directory D:/Coding/Project/Cartly`, then make a first commit (`.gitignore` already excludes `data/`, `build/`, `Kaggle Output/`, `models/`, `.venv/`, `.env`, `deploy/qdrant_storage/`).
3. Phase 1 benchmarks: Qwen sizes on the real prompt shape, Laya speed, encoder speed fix (ONNX), Oracle VM numbers.
4. Phase 5: rule parser with lexicons (incl. Hinglish), training data, ~300 hand-written G1 queries, fine-tune Laya, calibrate, ONNX.
5. Then Phases 6–10 per `docs/09-evaluation-and-phases.md`.

Optional leftovers from Phase 3: grocery pack read for veg marks (about 1 GPU hour), hand spot-check of ~30 G5 labels, deleting `data/catalog_prev/` and `data/interim/pool_prev.parquet` (old copies).

---

## 6. File map

| Path | What |
|---|---|
| `progress.md` | Live tracker: phase tables, step results, measured numbers, decisions log, environment notes. The main source of truth |
| `docs/01`–`13`, `docs/README.md` | The plan. README has the reading order, locked decisions, open decisions, glossary |
| `docs/Cartly-Architecture-Notes.pdf` | 31-page hand-drawn style overview with diagrams |
| `scripts/catalog/` | Phase 2–3 laptop scripts, named by step (`s26_clean.py`, `s31_rules.py`, `s38_finish.py`, ...) |
| `scripts/kaggle/` | Kaggle kernel templates and builders (`s34_build.py` + `s34_vision_tag_template.py`, ...) |
| `build/kaggle/sNN/` | Built kernels and dataset folders pushed to Kaggle (git-ignored) |
| `config/` | `settings.yaml`, `retrieval.yaml`, `category_profiles.yaml` (18 groups), `category_stats.json` |
| `backend/app/retrieve/` | Phase 4 retrieval engine |
| `backend/tests/` | pytest |
| `eval/` | Ablation and encoder benchmarks |
| `tools/label/` | Browser label page used for G5 (serve with the `label-tool` entry in `.claude/launch.json`, port 8765) |
| `deploy/docker-compose.yml` | Qdrant |
| `data/raw/` | Source datasets (2.1 GB) |
| `data/interim/` | Intermediate outputs, Kaggle downloads (`tags/`, `gen/`, `embed/`, `pilot/`) |
| `data/catalog/` | Final catalog, sqlite, vectors, scores, reports; `lite/` = 10k subset |
| `data/eval/` | G5 labels and checks, G2 queries, ablation and bench JSON |
| `data/images/384/` | 384 px product images, sharded by last two ASIN characters |

`data/` is about 4.6 GB and not in git. The Phase 3 artifacts can be restored from the Hub dataset `mithil77/cartly-artifacts`.

---

## 7. Environment gotchas (learned the hard way)

- Python 3.13.7, pandas 2.3.1, pyarrow 22, torch 2.12.1+cpu, Kaggle CLI 2.2.4, huggingface_hub 2.2.0, Node 24, Docker Desktop with WSL2, Poppler.
- Windows console is cp1252: run Python with `-X utf8` (scripts are run as `python -I -X utf8 <script> ...`) or `₹` crashes prints. Run `kaggle kernels output` with `PYTHONUTF8=1`.
- Kaggle: one kernel slug per run that may overlap — the CLI/API only download the **latest version's** output (a reviews run was lost this way). Kernel source must stay under 1 MB; put big lists in the dataset. Kaggle unpacks `.gz` inputs when mounting a dataset.
- Newer transformers return an output object from `get_image_features`; take `pooler_output`.
- Pilot every generation step on ~400 items before a full run; both text pilots caught real faults.
- Long jobs started as chat background commands got killed. Start them detached (`Start-Process` with a log file) and poll. Keep the laptop awake: `powercfg /change standby-timeout-ac 0` (restore afterwards).
- Playwright's bundled Chromium fails to launch here; use `p.chromium.launch(channel="msedge")` for HTML→PDF.
- Bash heredocs with many quotes break in the Claude tool; write the script to a file and run it.

---

## 8. Old chat sessions (for reference only, not visible from the new account)

| Date | What happened |
|---|---|
| 2026-10-13 | Planning: read `read.md`, wrote docs 01–11 and the PDF; second pass added diagrams and doc 11 |
| 2026-10-13 | Q&A session: dataset stages, guardrails (doc 12 added), session memory design, 18 groups vs fine categories |
| 2026-10-13 → 15 | Main build session: `progress.md`, Phase 2 end to end, TV fix, all of Phase 3 incl. overnight Kaggle runs, Phase 3 summary |
| 2026-10-14 → 15 | Side Q&A: data sizes, column samples, Kaggle quota and run status |
| 2026-10-15 | Phase 4 with parallel subagents (two waves): Qdrant, retrieval engine, encoders, G2, ablation |
