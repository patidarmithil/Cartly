# Phase 4: how to use it

Phase 4 is the retrieval core. You give it a query plan and get back 12 ranked products with match reasons. Hybrid search covers text, image and keyword lists, followed by weighted fusion, the ranker, variety and relaxation. No language model is involved yet: plans are typed by hand, and the rule parser and Laya that write them arrive in Phase 5.

Everything runs through one file:

```
python phase4/run.py <command> [options]
```

Run it from anywhere. It switches to the project root itself. Run `python phase4/run.py` with no command to list them all.

## Before the first run

1. **Start Docker Desktop** and wait until it says it is running. Qdrant runs inside it.
2. **Install the Python packages** (one time only):
   ```
   pip install "qdrant-client>=1.19" transformers tokenizers sentencepiece protobuf pytest
   ```
   torch, numpy, pandas, pyarrow and PyYAML are already on the laptop.
3. **Have the catalog in place.** You need `data/catalog/` (full) and `data/catalog/lite/`, with `catalog.parquet`, `vec_txt.npy`, `vec_img.npy` and their `*_asins.json` files. These are the Phase 3 outputs. On a fresh machine, pull them from the Hub dataset `mithil77/cartly-artifacts`.
4. **First model download.** The first search or encoder run downloads Qwen3-Embedding-0.6B (about 1.2 GB) and SigLIP2 base (about 0.8 GB) from Hugging Face into the normal HF cache. Later runs reuse them.

## The everyday sequence

```
python phase4/run.py up              # start Qdrant
python phase4/run.py status          # check it answers and see which collections exist
python phase4/run.py search          # interactive search on the lite profile
python phase4/run.py down            # stop Qdrant when finished (the index is kept)
```

The index survives `down` and restarts, because it lives in the Docker volume `cartly_qdrant_storage`. You only rebuild it when the catalog changes.

## Commands

| Command | What it does | Time |
|---|---|---|
| `up` / `down` | Start or stop the Qdrant container (`deploy/docker-compose.yml`, Qdrant v1.19.1, ports 6333 REST and 6334 gRPC) | seconds |
| `status` | Shows whether Qdrant answers and lists the collections | instant |
| `index lite --recreate` | Builds the collection `products_lite` (10,000 products) | ~30 s |
| `index full --recreate` | Builds the collection `products` (100,000 products) | ~5 min |
| `check-encoders` | Checks the query encoders against the stored product vectors (text cosine should be 1.0000, image ~0.97) and prints sanity top-5s | ~2 min |
| `bench-encoders` | Times the encoders on CPU at 2 and 8 threads, fp32 and int8. Writes `data/eval/bench_encoders.json` | ~10 min |
| `test` | All tests: ranker unit tests and engine integration tests against `products_lite` (the integration tests skip themselves if Qdrant is down) | ~1 min |
| `search ...` | The query tool, described below | — |
| `g2-sample` | Re-picks the 2,000 G2 hold-out products and rewrites the facts batches. **This overwrites G2. Do not run it unless you mean to redo the test set.** | seconds |
| `g2-merge` | Joins `queries_0..4.jsonl` into `g2.jsonl` | instant |
| `ablation` | Runs G2 through ablation rows 1–5, 5p and 8 on the full collection. Writes `data/eval/ablation_g2.json` and `eval/ablation_g2.md` | ~15 min (query vectors cached after the first run) |
| `all` | Runs up, index lite, index full, test and ablation in one go | ~25 min |

Always pass `--recreate` when rebuilding. Without it, the build adds points to an existing collection.

## The search tool

Lite is the default. Add `--profile full` for the full 100k catalog.

**Interactive mode** loads the models once, so each later query is fast:

```
python phase4/run.py search --profile full
```

Type one line per search: plain text, the flags below, or a whole plan as JSON. Ctrl+C quits.

**One-shot examples:**

```
python phase4/run.py search -q "black running shoes for men" --group footwear --max 3000
python phase4/run.py search -q "money education books" --group books
python phase4/run.py search -q "16gb ram i5 laptop" --group laptops_computers --max 60000 --sort price_asc
python phase4/run.py search -q "blue jeans" --group mens_clothing --soft color_family=blue --boost logo_brands=nike
python phase4/run.py search --like B07WRY9H86                      # more like this product
python phase4/run.py search --like B07WRY9H86 -q "in red"          # like this, but changed
python phase4/run.py search --plan my_plan.json                    # a full plan from a file
python phase4/run.py search -q "wireless earbuds" --json           # raw result as JSON
```

| Flag | Meaning |
|---|---|
| `-q "text"` | Search text |
| `--group G` | Category: sets the category profile (fusion weights, ranking rules) **and** a hard `category_l1` filter. Groups: `womens_clothing mens_clothing footwear bags_watches_accessories jewellery mobiles laptops_computers audio tv_cameras_wearables home_kitchen beauty sports toys_baby car_bike stationery books grocery digital` |
| `--max N` / `--min N` | Budget in ₹. A budget hides products with no price, which includes every book |
| `--hard f=v1,v2` | Must match (repeatable) |
| `--soft f=v1,v2` | Should match. Dropped first when relaxing |
| `--boost f=v1,v2` | Raises the score when matched. Never excludes |
| `--exclude f=v1,v2` | Must not match |
| `--like ASIN` | Anchor product: "more like this", or "like this but changed" together with `-q` |
| `--sort` | One of `relevance` (default), `price_asc`, `price_desc`, `rating`, `popularity` |
| `--page N` | Next page of results |
| `--no-rank` / `--no-relax` | Switch off the ranker or the relaxation, to compare |
| `--profile lite\|full` | Which collection to search |

**Fields you can filter on:** `category_l1`, `category_l2`, `brand_key` (brand, lower-case), `author_key`, `gender` (men, women, boys, girls, unisex), `color_family`, `colors`, `pattern`, `logo_brands` (lower-case), `topics`, `audience`, `diet`, `veg_mark`, `image_role`, `has_image`, `has_vec_img`. Numeric fields come through `--max`/`--min` or a plan's `price`.

**A plan as JSON** (the shape the decision layer will produce in Phase 5; schema in `backend/app/retrieve/plan.py`):

```json
{
  "search_text": "blue jeans with nike logo print",
  "profile": "mens_clothing",
  "hard_filters": {"category_l1": ["mens_clothing"]},
  "soft_filters": {"color_family": ["blue"]},
  "boosts": {"logo_brands": ["nike"], "brand_key": ["nike"]},
  "price": {"max_inr": 3000},
  "sort": "relevance"
}
```

Leave `weights` out to use the category profile's weights. Set it, for example `{"img": 0.5, "txt": 0.3, "sparse": 0.2}`, to override them.

**Reading the output.** Each row shows rank, ASIN, title, price, rating, group, score and up to three match reasons. Below the rows:
- **relax step and message**: shown when too few products matched, so filters were loosened, for example "Showing close matches".
- **timings line** in ms per stage. `search_total` is everything except the encoders.

## Where the code lives

The code stays in the layout from `docs/01-architecture.md`, and `phase4/run.py` calls it there.

| File | Role |
|---|---|
| `config/settings.yaml` | Profiles (lite/full: data folder, collection name), Qdrant URL, encoder models |
| `config/retrieval.yaml` | List sizes, fusion presets, ranker weights, penalties, variety, relaxation. **Tune here, not in code** |
| `config/category_profiles.yaml` | Per-group image role, fusion weights, ranking rules |
| `deploy/docker-compose.yml` | Qdrant container |
| `backend/app/config.py` | Loads the three YAML files and picks the profile (`CARTLY_PROFILE` env var or `--profile`) |
| `backend/app/retrieve/plan.py` | `QueryPlan`, the input to everything |
| `backend/app/retrieve/payload.py` | What each Qdrant point stores, and which fields are indexed |
| `backend/app/retrieve/sparse.py` | BM25 tokeniser and keyword vectors |
| `backend/app/retrieve/ids.py` | Point id from ASIN |
| `backend/app/retrieve/index_build.py` | Builds a collection |
| `backend/app/retrieve/encoders.py` | Query encoders: Qwen3-Embedding text and SigLIP2 text/image |
| `backend/app/retrieve/search.py` | Filters, the three lists in one Qdrant call, weighted RRF fusion, fetch, anchor vectors |
| `backend/app/retrieve/profiles.py` | Category profiles and fusion weights |
| `backend/app/retrieve/rank.py` | Ranker, variety, match reasons, known-item check |
| `backend/app/retrieve/relax.py` | Relaxation steps 0–5 |
| `backend/app/retrieve/engine.py` | `search(plan)`: the whole pipeline with per-stage timings |
| `backend/app/retrieve/cli.py` | The search tool |
| `backend/tests/` | `test_rank.py` (unit), `test_engine.py` (integration on lite) |
| `eval/g2/make_sample.py`, `eval/g2/merge.py` | Build the G2 test set |
| `eval/check_encoders.py`, `eval/bench_encoders.py` | Encoder correctness and speed |
| `eval/ablation.py` | The ablation run |

**Data written by Phase 4** (all under `data/`, so outside git):
- `data/eval/g2/`: `holdout_asins.json` (**keep these out of any Phase 5 training data**), `facts_*.jsonl`, `queries_*.jsonl`, `g2.jsonl`, and the cached query vectors `qvec_*.npy`
- `data/eval/bench_search.json`, `data/eval/bench_encoders.json`, `data/eval/ablation_g2.json`

## Using it from Python

```python
from backend.app.retrieve.plan import QueryPlan, Price
from backend.app.retrieve import engine

plan = QueryPlan(search_text="black running shoes", profile="footwear",
                 hard_filters={"category_l1": ["footwear"]}, price=Price(max_inr=3000))
res = engine.search(plan, profile="full")
for it in res["items"]:
    print(it["asin"], it["payload"]["title"][:60], it["reasons"])
print(res["relax_step"], res["message"], res["timings_ms"])
```

Run it from the project root with `python -X utf8`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Qdrant is not reachable` | Start Docker Desktop, then `python phase4/run.py up` |
| `Collection products_lite not found` | `python phase4/run.py index lite --recreate` (or `full`) |
| `UnicodeEncodeError` on ₹ | Run through `phase4/run.py`, which sets UTF-8, or add `-X utf8` |
| First search takes 20–60 s | Models downloading/loading, plus the in-process payload cache (~0.5 GB, 5–20 s to build, `fetch.payload_cache` in `config/retrieval.yaml`). Use interactive mode so this happens once. The first query in a process also shows a higher `search_total` (~100 ms cold vs ~12–33 ms warm) |
| A query is slow (~0.4–0.7 s) | That is the text encoder on CPU. Qdrant search plus ranking is far smaller; see `search_total`. Making the encoder faster is Phase 1 work (ONNX) |
| A budget on books returns nothing | Expected: books have no ₹ price, and a budget hides unpriced products |
| `git` says "dubious ownership" | One time only: `git config --global --add safe.directory D:/Coding/Project/Cartly` |
