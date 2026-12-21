# Cartly — Planning Docs

Cartly is an AI shopping assistant over a ~100k-product Amazon India catalog. A user types (or speaks, or uploads a photo of) what they want, and gets ranked product cards plus a short grounded explanation. It is a portfolio project whose point is to show a real retrieval system: hybrid vector search, a fast decision model (Laya), and a small self-hosted language model (Qwen), all running at ₹0 on the user's own laptop. There is no hosted demo: anyone can run it from the repository, with the models on Hugging Face and the catalog on Kaggle.

This folder is the design: one document per part, written before each part was built and kept up to date as it was measured. To install and use Cartly, read the [README](../README.md) first. Phases 2 to 5 and 8 are done, 6, 7 and 9 are in progress; [progress.md](../progress.md) tracks where things stand. Numbers marked *estimate* are planning guesses not yet replaced by measurements.

## Read in this order

| # | Doc | What it answers |
|---|-----|-----------------|
| 01 | [Architecture](01-architecture.md) | What the parts are and how one request flows through them |
| 02 | [Dataset](02-dataset.md) | Which data, which categories, how the 100k catalog is built |
| 03 | [Offline feature pipeline](03-offline-feature-pipeline.md) | Everything computed before any user arrives (the "pre-training" part) |
| 04 | [Retrieval and ranking](04-retrieval-ranking.md) | How a query becomes 12 good products |
| 05 | [Laya decision layer](05-laya-decision-layer.md) | What Laya decides, how it is fine-tuned and served |
| 06 | [Qwen language layer](06-qwen-language-layer.md) | What Qwen writes, which size, how it stays fast and truthful |
| 07 | [Latency and optimization](07-latency-optimization.md) | The time budget and every lever to hit it |
| 08 | [Running locally and distribution](08-deployment.md) | How a user sets Cartly up and runs it, and what is published on Hugging Face and Kaggle |
| 09 | [Evaluation and phases](09-evaluation-and-phases.md) | How we know it works, and the build order |
| 10 | [Frontend experience ideas](10-frontend-experience-ideas.md) | Ideas for a non-chatbot interface (design comes later) |
| 11 | [Query cases by category](11-query-cases-by-category.md) | What people ask in each of the 18 groups, and what the system does with it |
| 12 | [Guardrails, privacy and abuse limits](12-guardrails.md) | How the system stays on topic, private, truthful and standing under load |
| 13 | [Data report](13-data-report.md) | What the 100,000-product catalog actually holds: counts per group, images, prices, what was dropped. Measured, written by a script |
| 14 | [Licence check](14-licence-check.md) | What each source dataset and model allows, what the release ships and what it leaves out. Phase 9 |

The hand-drawn overview of all of this is [Cartly-Architecture-Notes.pdf](Cartly-Architecture-Notes.pdf).

## Decisions already made

| Topic | Decision |
|-------|----------|
| Purpose | Portfolio / resume project, demo-level traffic |
| Builder | Solo. Phases are ordered steps, not dates |
| Budget | ₹0. Free Kaggle GPUs for offline jobs; Hugging Face, Kaggle and GitHub for distribution |
| Where it runs | Locally on the user's machine, from setup instructions. No hosting (decided 2026-10-27, after Oracle and free Hugging Face Spaces both failed) |
| Distribution | Weights in a public Hugging Face model repo, catalog in a public Kaggle dataset, code on GitHub, all downloaded by one setup script |
| Models | Laya for decisions, Qwen family for language. Qwen size is picked by benchmark |
| Catalog | ~100k products in 18 groups, Amazon India, prices in ₹ where the source has them, each with an Amazon link |
| Groups | Fashion, electronics, home, beauty, sports, toys, car, stationery, and also books, grocery and digital goods |
| Images | Optional. Each group has an image role (`visual`, `supporting`, `minimal`). A product with no image stays in the catalog and is found by text |
| Per-group behaviour | One category profile per group (config, not code): weights, attributes, rule slots, note style |
| Reviews | Per-product summaries computed offline, where review text exists |
| Query inputs | Text, "more like this" on a product, image upload, voice |
| Training | Offline feature extraction, Laya fine-tune, embedding fine-tune, Qwen LoRA (last, only if needed) |
| Offline compute | Bigger open models on free Kaggle GPUs. Laptop has no discrete GPU |
| Latency | 3–5 s for a full answer is acceptable. Cards appear first, staged events drive animation |
| Language | English, plus Hinglish if it passes the accuracy gate. Otherwise English only |
| Accounts | None. One local user; history kept in a local SQLite file |

## Decisions still to make

Each of these is settled by a measurement, in the phase named. None is a matter of taste.

| Decision | Options | Settled by | Phase |
|----------|---------|-----------|-------|
| Base catalog | Dataset A, B, or both | Profiling check in [02](02-dataset.md) | 2 |
| Source for books, grocery, digital goods | India dataset, or Amazon Reviews 2023 without ₹ prices | Share of each group with a ₹ price | 2 |
| How many products get review summaries | Settled: books only. The ASIN match rate measured about 1%, so the join was dropped | Overlap against the full ASIN index | 2 |
| Qwen size | 0.6B, 0.8B, 1.7B, 2B | First word ≤ 2.5 s, note ≤ 6 s, faithful ≥ 97% on the reference laptop | 1, 6 |
| Laya checkpoint | English or multilingual | Gap on English test queries (5-point gate) | 5 |
| Laya precision | Full or 8-bit | Speed on the laptop, accuracy loss under 1 point | 1, 5 |
| One `category_l1` question or two | 19 options, or super-group then group | Accuracy of the 19-option question | 5 |
| Vision model for tagging | Qwen3-VL 4B or 8B, Qwen3.5 4B or 9B, or SigLIP2 prompts | 500-product pilot: accuracy and GPU hours | 3 |
| Read grocery pack text with the vision model | Yes or no | 50 grocery items in the pilot | 3 |
| Fine-tune the text encoder | Yes or keep the base model | Recall@50 up 3 points | 8 |
| Fine-tune SigLIP2's text side | Yes or no | Visual nDCG@10 up 3 points | 8 |
| Qwen LoRA | Yes or no | Only if prompt-only Qwen misses its targets | 8 |
| Fusion and ranking weights | Starting values in [04](04-retrieval-ranking.md) and [11](11-query-cases-by-category.md) | Grid search on the test set | 8 |
| Laya confidence cut-offs | 0.45 and 0.75 are placeholders | Calibration set | 5 |
| Head-noun rule or Laya for two category words | Rule first, or always Laya | Error count on the test set | 5 |
| Qdrant without Docker | Docker only, or also a native binary path | Whether setup works for users without Docker | 9 |
| What can be republished | Full catalog on Kaggle, or a partial one plus a rebuild script | Licence of each source dataset and model | 9 |
| Frontend design | Twelve ideas in [10](10-frontend-experience-ideas.md) | Your choice, after the backend works | 10 |

## Five things to know before reading further

1. **The catalog and the reviews come from different places.** Amazon India datasets carry price, rating, image and link but no description or review text. The plan to borrow them from the Amazon Reviews 2023 dataset by ASIN was dropped when Phase 2 measured a match rate of about 1%. Descriptions are generated offline, and only books, which come from that dataset, have review summaries.
2. **Cartly runs on the user's laptop, beside their browser.** RAM is now the tight resource (about 5 GB free on the reference laptop in normal use), so there is a lite profile for small machines. Hosting was dropped on 2026-10-27; see [08](08-deployment.md).
3. **Qwen3-1.7B may be too slow for the 3–5 s target on a laptop CPU.** A smaller Qwen (0.6B–0.8B) is the likely choice. Phase 1 decides with real numbers.
4. **Laya must be fine-tuned.** Its model card says the base checkpoints score near chance zero-shot. The plan includes building the training set.
5. **"Pre-training" here means two things:** running models once over the catalog to extract features, and fine-tuning three models on data generated from the catalog. No model is trained from scratch.

## Glossary

| Term | Meaning here |
|------|--------------|
| ASIN | Amazon's product ID. `https://www.amazon.in/dp/<ASIN>` is the product page |
| Dense vector | A list of numbers representing meaning. Close vectors mean similar things |
| Sparse vector / BM25 | Keyword matching with term weights. Good for exact tokens like "RTX 4060" |
| Hybrid search | Running dense and sparse searches together and merging the results |
| RRF | Reciprocal Rank Fusion. Merges ranked lists using only positions, not raw scores |
| Payload | The structured fields stored next to a vector in Qdrant (price, brand, colors) |
| GGUF | The file format llama.cpp loads. Q4_K_M is a 4-bit quantization level |
| ONNX | A portable model format. ONNX Runtime runs encoders fast on CPU |
| LoRA | A small set of extra weights trained on top of a frozen model |
| TTFT | Time to first token: how long before Qwen's first word appears |
| VLM | Vision-language model. Reads an image and writes text about it |
| SSE | Server-Sent Events. One HTTP response that streams many small messages |
