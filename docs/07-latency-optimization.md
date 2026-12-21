# 07 — Latency and Optimization

The machine is the user's own laptop, which is also running a browser. The reference is an i5-12500H with 16 GB and no GPU. The goal is that it never *feels* slow. That takes two things: doing less work per request, and showing progress the moment there is any.

## Targets

| Moment | Median target | 95th percentile |
|--------|---------------|-----------------|
| First `status` event | 100 ms | 250 ms |
| `filters` chips shown | 0.6 s | 1.2 s |
| `cards` shown | 1.0 s | 1.8 s |
| First word of the note | 3.0 s | 5.0 s |
| Note complete | 6.0 s | 9.0 s |
| Sort, page, filter change | 0.3 s | 0.6 s |
| "More like this" | 0.4 s | 0.8 s |

You said 3–5 s overall is fine. These targets put something useful on screen within one second and finish inside that window in the common case.

## Budget for one new search

All figures are estimates until Phase 1 measures them on the reference laptop.

| Step | Budget | Running total |
|------|--------|---------------|
| Network in, session load | 50 ms | 0.05 s |
| Rule parser | 5 ms | 0.06 s |
| Laya decision pass | 150–600 ms | 0.2–0.7 s |
| Query encoders (text and image-text). The image-text encoder is skipped for books, grocery and digital goods | 80–250 ms | 0.3–0.9 s |
| Qdrant hybrid search | 20–60 ms | 0.3–1.0 s |
| Fusion, ranking, match reasons | 10 ms | **cards out** |
| Qwen reads the prompt | 1.5–3 s | first word |
| Qwen writes ~60 tokens | 2–4 s | **done at ~4–7 s** |

Laya and Qwen prompt reading are the two large unknowns. Everything else is small and predictable.

## The five levers

### 1. Do not do the work

| Technique | Saving |
|-----------|--------|
| Route follow-ups (sort, page, filter) to backend-only paths | Skips Laya, encoders and Qwen |
| Call Qwen only when an explanation is wanted | Removes seconds from about half of turns |
| Exact-phrase commands skip Laya | ~0.3 s on common follow-ups |
| Skip the SigLIP2 text encoder when the category profile gives images zero weight | One encoder pass on every book, grocery and digital query |
| Result cache keyed by the normalised query plan | Popular queries become free |
| Decision cache for Laya, embedding cache for encoders | Repeated text is never encoded twice |
| Response cache for Qwen keyed by task, product set and need | Repeated questions answer instantly |

### 2. Do the work earlier

Everything in [03](03-offline-feature-pipeline.md): tags, captions, vectors, review summaries and scores are computed before any user arrives. At request time the catalog is only read.

### 3. Do less of it

| Technique | Detail |
|-----------|--------|
| Short inputs to encoders | Query capped at 64 tokens, Laya's state at ~120 |
| Short Qwen prompts | ~170 new tokens. Four products, one line each |
| Hard output caps | 60, 80 or 110 tokens by task |
| Smaller vectors | Text vectors cut to 512 dimensions. The model is trained so that the first dimensions carry most of the meaning |
| 8-bit weights | Encoders and Laya as 8-bit ONNX where accuracy holds. Qwen at 4-bit |
| 8-bit vectors in the index | Searched in RAM, rescored against full precision for the final few dozen |
| Small candidate sets | 100 per list, 60 after fusion, 12 shown |
| No thinking mode | Reasoning tokens are unseen latency |

### 4. Do it once

| Technique | Detail |
|-----------|--------|
| Fixed prompt opening, cached | The first ~150 tokens of every Qwen prompt are identical, so they are processed once at start-up |
| Models loaded at boot and warmed | No first-request penalty |
| Memory locked | The model is never swapped to disk |
| Connections kept open | To Qdrant and to the llama.cpp server |
| Anchor vectors reused | "More like this" reads stored vectors and runs no encoder |

### 5. Make the wait feel short

| Technique | Detail |
|-----------|--------|
| Staged events | `status`, `filters`, `cards`, `note`, each arriving as soon as it exists |
| Code-built match reasons and headline | A complete answer exists before Qwen starts |
| Token streaming | The note appears word by word |
| Honest progress | Stage names reflect real stages, so the animation is information, not decoration |

## Cache layers

| Cache | Key | Lives in | Size |
|-------|-----|----------|------|
| Query embedding | Normalised text + model version | API memory, least-recently-used | 10k entries |
| Laya decision | Normalised message + state hash | API memory | 10k entries |
| Search result | Hash of the query plan | API memory, short expiry | 2k entries |
| Qwen response | Task + sorted product IDs + normalised need | API memory | 2k entries |
| Qwen prefix | The fixed prompt opening | llama.cpp slot | 1 |
| Session state | Conversation ID | API memory, written behind to local SQLite | Active sessions |

One API process holds them all. No Redis: it would be another service on the user's machine for no gain with one user. A restart empties the caches, and they refill on their own.

## Sharing the CPU

Three things want CPU, beside whatever else the user has open: Laya with the encoders, Qdrant, and Qwen. Rules that keep the fast path fast:

1. **One Qwen generation at a time.** A second request waits in a short queue.
2. **Search has priority.** The llama.cpp process runs at lower priority, so new cards are not starved by an earlier note.
3. **Queue limit of two.** A third waiting note is not generated. That user sees the code-built headline, which is still a full answer.
4. **Cards never wait in the Qwen queue.** They are sent before the generation request is even made.

When two tabs search at the same moment, both get cards a little slower and their notes arrive one after the other. That is acceptable for one person's machine, and it is stated honestly in the benchmark report.

## Model-specific tuning

**Encoders and Laya (ONNX Runtime).** Thread count from config: 4 by default, 2 measured as the low-end figure. Graph optimisations on. Compare full precision and 8-bit for both speed and accuracy. Fixed short maximum length. Tokeniser loaded once.

**Qwen (llama.cpp).** Use the official prebuilt release for the platform at a pinned build tag (Windows: the CPU x64 zip), so users need no compiler. Building from source is an optional speed test, not the default. Thread count from config: 4 by default, 2 measured. Compare Q4_K_M with a lighter 4-bit variant. Use schema-constrained output only on the rewrite path, since constraining adds per-token cost.

**Qdrant.** Payload indexes on every filtered field. 8-bit quantization held in RAM. Search effort tuned to the lowest value that keeps recall. Three searches in one request.

**API.** One async process. Fast JSON library. No compression on the event stream, since it delays small messages. Local database writes happen after the response, never before.

## Measuring

Every request logs one line with the duration of each step, the path taken, cache hits, and for Qwen the prompt tokens, output tokens and both speeds. The same timings go to the browser in the `done` event, so the interface can show a timing strip. That strip is a good portfolio detail.

### Benchmark protocol

| Item | Setting |
|------|---------|
| Query set | 50 fixed queries covering every path |
| Runs | 3 warm-up, then 5 measured, median and 95th percentile reported |
| Concurrency | 1 and 2 simultaneous browser tabs (`read.md` asked for 4 users when hosting was planned) |
| Machines | The reference laptop at 2 and 4 threads. Other machines from `scripts/bench/machine_bench.py` when users send them |
| Recorded | Per-step time, first-token time, both Qwen speeds, peak memory |

Phase 1 table (laptop rows measured 2026-10-27 with llama.cpp b11516, Firefox open; the rest still empty). The "fully cached" first token comes from `eval/qwen_bench.py`, which repeats the same prompts, so llama-server reuses the whole prompt; the new-prompt figures come from the warm-up and a 5-case G4 run:

| Model | Precision | Prompt tok/s | Gen tok/s | First token | 60-token total | RAM |
|-------|-----------|--------------|-----------|-------------|----------------|-----|
| Qwen3-0.6B, laptop 2 threads | Q4_K_M | 219 (new prompt) | 34 | ~1.2 s new prompt; 0.58 s fully cached | 2.3 s | 1.16 GB |
| Qwen3-0.6B, laptop 4 threads | Q4_K_M | not measured on a new prompt | 58 | 0.53 s fully cached | 1.5 s | 1.16 GB |
| Qwen3.5-0.8B | Q4_K_M | | | | | |
| Qwen3-1.7B | Q4_K_M | | | | | |
| Qwen3.5-2B | Q4_K_M | | | | | |
| Laya English | fp32 / int8 | — | — | per call: | | |
| Laya multilingual | fp32 / int8 | — | — | per call: | | |

## When things are slow: degrade in order

| Level | Trigger | Behaviour |
|-------|---------|-----------|
| 0 | Normal | Full pipeline |
| 1 | Qwen queue full | Cards and code-built headline, no note |
| 2 | Laya slower than 1.5 s or failing | Rules only: treat as a new search with whatever the parser found |
| 3 | An encoder failing | Keyword search with filters only |
| 4 | Qdrant down | Clear error with a retry. Nothing fake is shown |

Each level still returns real products. That is the practical meaning of invariant 6 in [01](01-architecture.md).
