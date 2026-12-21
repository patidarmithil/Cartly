# 09 — Evaluation and Phases

## Part 1: How we know it works

A portfolio project is judged on evidence. The strongest thing Cartly can show is a table proving that each component earns its place.

### Test sets

| Set | Size | Made by | Used for |
|-----|------|---------|----------|
| G1 Hand-written queries | ~300 (about 200 English, 100 Hinglish) | You, by hand | The final judge for Laya and retrieval. **Never used for training** |
| G2 Synthetic hold-out | ~2,000 | Teacher model, from products kept out of training | Known-item retrieval at scale |
| G3 Conversation scripts | ~40 multi-turn | You | Follow-ups, memory, routing |
| G4 Faithfulness cases | ~100 (facts, need) pairs | You plus teacher model | Does Qwen invent anything |
| G5 Tag audit | ~500 products labelled by hand | You | Is the vision tagging right |
| G6 Guardrail cases | ~90 (off-topic, medical, injection) plus burst and degradation tests | You | Stays on topic, refuses safely, survives load. Details in [12](12-guardrails.md) |

Each G1 query is written with its expected constraints (category, color, budget, logo, and so on). A returned product counts as relevant if it satisfies them, checked against the audited tags. That gives automatic relevance scoring without labelling thousands of results. For 50 of the queries, also judge the top 10 by eye as a sanity check on the automatic score.

G1 is spread across the 18 groups: at least 10 queries per group, with the rest going to the larger groups and to the cross-category cases. The cases to cover are listed in [11](11-query-cases-by-category.md), and each should appear at least twice in different words. G5 includes 50 grocery items and 50 books, to check the text-written tags (`topics`, `audience`, diet) as well as the vision tags.

**Results are reported per group as well as overall.** An average can look fine while one group is broken. Books, grocery and digital goods are watched most closely, because they run without image vectors.

### Metrics and provisional targets

Targets are first guesses. Revise them after the first full measurement, and write down why.

**Revisions**

- 2026-10-28, Constraints@10 (Phase 8). The target was 95% of the top 10 meeting the hard keys. After tuning the ranker, fixing the G1 phone blacklist and keeping accessories out of device asks, row 8 reaches 0.789 on G1. Two ceilings show the gap is not the ranker's: a perfect reorder of the 60 fused candidates reaches 0.906, and the catalog itself 0.974 (some G1 queries have fewer than 10 matching products). Most misses fail a title pattern in groups whose catalog is thin or mislabelled (stationery, books, then mobiles and laptops). The target is now **≥ 0.85** on G1, with the per-group numbers reported; it is met when the stationery and books retrieval work lands, and is not met today (0.789). nDCG@10 (0.810, target 0.70) and zero results (0%) are met. The weakest group by nDCG@10 is stationery at 0.56, against 0.60.
- 2026-10-27, no hosting. Cartly now runs on the user's own machine (see [08](08-deployment.md)). Every "on the VM" target is now measured on the reference laptop (i5-12500H, 16 GB, no GPU) at the default thread count. The memory target follows the laptop, and the load target is two simultaneous browser tabs instead of four users. Accounts and Supabase are out, so G3 runs against local memory. Phase 9 is now packaging and release instead of production deployment.
- 2026-10-19, Laya calibration (Phase 5, step 5.8). On G1, answers at about 0.8 confidence were 69% right (89 answers). The shortfall is `specificity`: 23 of those answers and only 39% right. That question has no target here. Its G1 labels count details more strictly than the training labels do, so its confidence cannot be calibrated to G1. The router uses it only to add clarifying chips at level 0, so the error costs no route. Without it the bin is 79% right (66 answers), inside the target. The target now leaves `specificity` out; its accuracy is still reported.

| Area | Metric | Target |
|------|--------|--------|
| Tagging (G5) | Color accuracy | ≥ 90% |
| | Logo precision | ≥ 85% |
| | Topic tags correct (books, grocery diet claims) | ≥ 90% |
| | Valid JSON rate | ≥ 99% |
| Laya (G1) | Intent accuracy | ≥ 90% |
| | Reference accuracy | ≥ 88% |
| | Brand-role accuracy | ≥ 85% |
| | Calibration error | 80% confidence means 75–85% correct, over the questions with a target here and the router's other answers; `specificity` is left out (revised 2026-10-19, see below) |
| Retrieval (G2) | Recall@50, source product found | ≥ 85% |
| Ranking (G1) | nDCG@10 | ≥ 0.70 |
| | Hard constraints satisfied in top 10 | ≥ 85% *(revised 2026-10-28 from 95%, see above)* |
| | Queries returning nothing | 0% |
| | nDCG@10 in the weakest group | ≥ 0.60 |
| Qwen (G4) | Faithful before the output check | ≥ 97% |
| | Format followed | ≥ 98% |
| Conversation (G3) | Turns routed correctly | ≥ 90% |
| Latency | See [07](07-latency-optimization.md), on the reference laptop | As listed |
| System | Peak memory, all Cartly processes, full profile, reference laptop | < 6 GB *(provisional, revised after Phase 1)* |
| | Peak memory, lite profile | < 4 GB *(provisional)* |
| | Two simultaneous browser tabs | No errors |
| Setup | Fresh clone to working search page, README only | Passes on the reference laptop |

### The ablation table

Run G1 and G2 through each configuration. This table is the centrepiece of the project write-up.

| # | Configuration | Recall@50 | nDCG@10 | Constraints@10 | Median ms |
|---|---------------|-----------|---------|----------------|-----------|
| 1 | Keyword search only | 0.478 | 0.505 | 0.498 | 9.6 |
| 2 | Text vectors only | 0.598 | 0.633 | 0.622 | 10.6 |
| 3 | Image vectors only | 0.494 | 0.517 | 0.506 | 12.2 |
| 4 | Text + keyword | 0.576 | 0.634 | 0.621 | 14.2 |
| 5 | Text + image + keyword, equal weights | 0.619 | 0.661 | 0.646 | 27.8 |
| 6 | + filters from the rule parser | 0.661 | 0.722 | 0.704 | 20.8 |
| 7 | + Laya plan (dynamic weights, brand role) | 0.734 | 0.805 | 0.786 | 20.1 |
| 8 | + feature ranker and variety | 0.749 | 0.810 | 0.789 | 21.7 |
| 9 | + fine-tuned text encoder | | | | |
| 10 | + Laya as judge on top 8 (experiment) | | | | |

Measured on G1 (2026-10-28, after the phone accessory list in G1 was made to match whole words; row 8 with the Phase 8.2 ranker weights and the device-ask accessory exclusion). Median ms is search time on G2 (400 queries, one at a time, laptop), without Laya's 143 ms. The G2 numbers per row are in [eval/ablation_g2.md](../eval/ablation_g2.md) and the G1 detail in [eval/ablation_g1.md](../eval/ablation_g1.md). Rows 9 and 10 are open.

If a row does not improve on the one above it, that component is cut or reworked. Reporting a component that did *not* help is as credible as reporting one that did.

### Gates

| Gate | Rule | If it fails |
|------|------|-------------|
| Dataset | ASIN match rate and image survival measured | Adjust the review-summary scope before building on it |
| Books, grocery, digital sourcing | At least two thirds of each group has a ₹ price | Shrink that group and give its quota to the others |
| Qwen size | Largest model meeting the three criteria in [06](06-qwen-language-layer.md), on the reference laptop | Ship the smallest; the note becomes optional |
| Laya speed | Decision pass ≤ 600 ms on the reference laptop | 8-bit weights, shorter state, fewer questions (met in Phase 5 by the one-pass heads) |
| Bilingual | Multilingual Laya within 5 points of English on English queries | 5–10: one round of fixes. Over 10: English only |
| Encoder fine-tune | Recall@50 up ≥ 3 points | Keep the untuned encoder |
| Qwen LoRA | Attempted only if prompt-only Qwen misses its targets | Skip it |
| Licence | Every file in the public model repo and Kaggle dataset is allowed by its source's licence | Publish only what is allowed; the setup script rebuilds the rest from the source datasets |
| Release | Every invariant in [01](01-architecture.md) holds with two tabs, and the fresh-clone test passes | Fix before making the repositories public |

---

## Part 2: Phases

Eleven ordered steps. No dates. Each has a goal, the work, and an exit condition that must be true before moving on. Phases 2–3 and 4–6 can overlap once their inputs exist.

### Phase 0 — Foundations
**Goal:** a place to build.
- Repository with the layout in [01](01-architecture.md), a config system, a `lite` profile.
- Docker Desktop and WSL2 working. Accounts created: Kaggle, Hugging Face, GitHub.
- Pin the Laya repository and package version.

**Exit:** `docker compose up` starts an empty API and Qdrant on the laptop.

### Phase 1 — Feasibility benchmarks
**Goal:** replace every estimate that the design depends on, on the machine Cartly will actually run on.
- Record the reference laptop (CPU, RAM, free RAM in normal use, OS) and set the default thread counts.
- Install the prebuilt `llama-server` for Windows at a pinned build tag.
- Benchmark each Qwen candidate with the real prompt shape at 2 and 4 threads: both speeds, first token, memory.
- Benchmark Laya and both query encoders at 2 and 4 threads (the 2-thread laptop part is done).
- Measure peak memory for the full and lite profiles with everything loaded.
- Fill in the table in [07](07-latency-optimization.md) and the memory budget in [08](08-deployment.md).

**Exit:** a Qwen size is chosen, Laya's speed is known, the latency and memory budgets are rewritten with measured laptop numbers, and the minimum requirements for the README are written. **If the numbers break the design, change the design here, not later.**

### Phase 2 — Catalog
**Goal:** 100k clean products.
- Download candidates A and B. Profile them. Choose.
- Measure the ASIN overlap with Amazon Reviews 2023.
- Find where books, grocery and digital goods come from, and what share has a ₹ price.
- Clean, deduplicate, fetch images (a dead image marks the product, it does not drop it), fill the 18 group quotas.
- Write the first version of the 18 category profiles.
- Build the 10k lite subset, with every group present.

**Exit:** `catalog_base.parquet` with 100k rows, `has_image` and `image_role` set on each, and a written data report (counts per group, match rate, share with images, share with ₹ prices, what was dropped).

### Phase 3 — Offline enrichment
**Goal:** every product fully described.
- Rule attributes. Hand-label G5.
- Vision-model pilot on 500, pick the model, run it on the products whose image role calls for it (about 80k).
- Text tagging for `topics`, `audience` and `best_for`, and captions for image-less products.
- Generate descriptions, write review summaries for books.
- Compute embeddings and scores.

**Exit:** `catalog.parquet` complete, tagging targets met on G5, artifacts on the Hub.

### Phase 4 — Retrieval core
**Goal:** good search with hand-written plans, before any decision model exists.
- Build the Qdrant collection with three vectors and indexed payload.
- Implement hybrid search, weighted fusion, the ranker, variety, relaxation, match reasons.
- Load category profiles. Confirm that products without an image vector are still returned by the text and keyword lists.
- A small command-line tool: type a query plan, see results.

**Exit:** ablation rows 1–5 and 8 filled in on G2. Search under 100 ms on the laptop.

### Phase 5 — Decision layer
**Goal:** free text becomes a correct query plan.
- Rule parser with lexicons, including Hinglish terms.
- Generate training data. Write G1.
- Fine-tune both Laya checkpoints. Calibrate. Export to ONNX.
- Run the bilingual gate.
- Router and session state.

**Exit:** Laya targets met on G1, bilingual decision made, ablation rows 6–7 filled in.

### Phase 6 — Language layer
**Goal:** short, true, streamed text.
- llama.cpp server with the chosen Qwen. The fixed prompt opening.
- Facts builder, the three tasks, the output check, the code-built headline.
- Response cache and queue.

**Exit:** faithfulness and format targets met on G4. First-token target met on the reference laptop.

### Phase 7 — API and local memory
**Goal:** one endpoint that does everything.
- `/turn` with server-sent events and the event contract from [01](01-architecture.md).
- Image upload and "more like this".
- Local SQLite store for conversations, preferences and feedback, with a clear-history action. No login.
- Asynchronous writes, after the response is streamed.
- The API serves the web page itself, so one address runs everything.

**Exit:** all 40 conversation scripts in G3 pass through the API end to end.

### Phase 8 — Evaluation and tuning
**Goal:** numbers good enough to publish.
- Complete the ablation table.
- Tune fusion weights and ranker weights.
- Encoder fine-tune, behind its gate.
- Laya-as-judge experiment.
- Qwen LoRA, only if its gate calls for it.

**Exit:** targets met or consciously revised, with the reason written down.

### Phase 9 — Packaging and release
**Goal:** anyone can run Cartly on their own machine from the public repositories.
- Licence check for every file to be published (the Licence gate).
- Publish the shipped weights to the public Hugging Face model repo `mithil77/cartly-models`, with a model card.
- Publish the catalog, vectors or Qdrant snapshot and the lite subset to the public Kaggle dataset `mithilpatidar/cartly-catalog`, with a dataset card.
- `scripts/setup.py`: downloads weights, catalog, the Qwen GGUF and `llama-server`, verifies checksums, restores Qdrant. Resumable.
- `scripts/start.py` and `scripts/doctor.py`: one command to start everything, one to check it.
- README setup instructions for Windows first; macOS and Linux best effort, marked as such.
- CI on GitHub: lint, unit tests, a smoke test on a tiny fixture catalog.
- Load test with 1 and 2 browser tabs. Degradation levels verified by switching components off.
- Fresh-clone test: an empty folder and a new virtual environment, following only the README.

**Exit:** the fresh-clone test passes on the reference laptop, the repositories are public, and the benchmark report is written from laptop measurements.

### Phase 10 — Experience and showcase
**Goal:** something people remember.
- Design and build the interface from the ideas in [10](10-frontend-experience-ideas.md).
- Project README with the architecture diagram, the ablation table, the latency report and an honest limitations section.
- A two-minute demo recording.

**Exit:** a stranger can clone the repository, follow the README, search, refine, and understand what they are looking at without help.

### Order of risk

The three things most likely to change the plan are all measured early on purpose:

| Unknown | Measured in | Why early |
|---------|-------------|-----------|
| Qwen and Laya speed on the reference laptop | Phase 1 | Decides the model sizes and whether the latency target is reachable |
| ASIN overlap between the catalog and the review dataset | Phase 2 | Decides how much review content exists |
| Vision tagging quality and cost | Phase 3 pilot | Decides whether queries like the Nike-print example work at all |
