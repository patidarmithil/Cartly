# 03 — Offline Feature Pipeline

This is the part you called "pre-training". It does two jobs:

1. **Feature extraction.** Run strong models once over all 100k products and store what they see: attributes, captions, vectors, review summaries, scores. No weights change.
2. **Fine-tuning.** Use the enriched catalog to generate training data, then adapt three models to shopping: Laya, the text encoder, and (last, only if needed) Qwen.

The reason it exists: at request time there are two CPU cores and a few hundred milliseconds. A question like "jeans with a Nike print" can only be answered instantly if someone already looked at every image and wrote down the answer.

## Where it runs

| Place | Used for | Limits to plan around |
|-------|----------|-----------------------|
| Laptop (i5-12500H, 16 GB, no discrete GPU) | Ingest, cleaning, rule parsing, image download, building the index, small tests | Around 5 GB of RAM free in practice. Sessions of 4–5 hours |
| Kaggle notebooks (free T4 GPUs) | Vision tagging, embeddings, review summaries, synthetic data, all fine-tuning | Weekly GPU quota (about 30 hours, verify) and a per-session time cap, so every stage must resume |
| Hugging Face Hub (private repos) | Storing parquet outputs, weights, the Qdrant snapshot | Free storage is enough at this scale |

Every stage reads a parquet file, writes a parquet file, and records what it did in a manifest. A stage that stops halfway continues from the last finished batch. That is not optional when the GPU session has a time cap.

## Stages

| # | Stage | Input → Output | Tool | Where | Cost *(estimate)* |
|---|-------|----------------|------|-------|-------------------|
| S0 | Ingest | CSV files → one parquet | Polars or DuckDB | Laptop | Minutes |
| S1 | Clean and select | Raw rows → 130k candidates, then 100k after S2 | Rules from [02](02-dataset.md) | Laptop | Minutes |
| S2 | Image fetch | URLs → 384 px JPEGs. A dead link sets `has_image = false`; the product stays | Async downloader with rate limit | Laptop | A few hours, ~5 GB |
| S3 | Rule attributes | Title → brand, color words, size, material, gender, numeric specs, pack weight, author, format | Lexicons and regex | Laptop | Minutes |
| S4 | Vision tagging | Image + title → attribute JSON + caption. Depth depends on `image_role` (see below) | Qwen vision model | Kaggle | The big one: several GPU sessions |
| S4b | Text tagging | Title + description → `topics`, `audience`, `best_for`, caption for image-less products | Teacher Qwen, text only | Kaggle | 1 session |
| S5 | Descriptions | Title, attributes and caption → a generated description. Books keep the description they came with | Teacher Qwen | Kaggle | 1–2 sessions |
| S6 | Review summaries | Top reviews → pros, cons, aspect scores. Books only | Teacher Qwen | Kaggle | Under one session (about 4,000 books) |
| S7 | Embeddings | Text and images → dense vectors, sparse terms | Qwen3-Embedding, SigLIP2, BM25 | Kaggle | Under an hour |
| S8 | Scores | Ratings and prices → quality, popularity, value | Arithmetic | Laptop | Seconds |
| S9 | Index build | Everything → Qdrant collection → snapshot | Qdrant | Laptop | Minutes |
| S10 | Training data | Catalog → synthetic queries with labels | Teacher Qwen + templates | Kaggle | 1 session |
| S11 | Fine-tunes | Training data → Laya, encoder, Qwen LoRA weights | See below | Kaggle | 1–2 sessions each |

Always run S4–S7 on 1,000 products first. Measure speed and check quality by eye before spending quota on 100k.

## S3 and S4: attributes

Two extractors fill the same fields. Rules are exact but shallow. The vision model is deep but occasionally wrong. Where both give a value and they disagree, keep both and let ranking treat agreement as a stronger signal.

### The image is optional

Stage S4 does not treat every product the same way. The group's `image_role` (defined in [02](02-dataset.md)) decides how much work an image gets.

| `image_role` | Has an image | S4 vision tagging | S4b text tagging | Image vector in S7 |
|--------------|--------------|-------------------|------------------|--------------------|
| `visual` | yes | Full schema: colors, pattern, style, occasion, logos, graphic, caption | `best_for` only | Yes |
| `supporting` | yes | Short schema: colors, form, caption | `best_for`, `topics` | Yes |
| `minimal` | yes | Skipped by default. Optional short read of cover or pack text | Full: `topics`, `audience`, caption | No |
| any | no | Skipped | Full, and it writes the caption | No |

Three results follow from this table. Roughly a fifth of the catalog never goes through the vision model, which is the most expensive stage. A product with no image still gets a caption and tags, written from text. And every product has a text vector and keyword terms, so every product can be found.

### Common attributes (every product)

| Field | Example | From |
|-------|---------|------|
| `brand` | Nike | Rules (known-brand list), then vision model |
| `colors` | ["blue", "white"] mapped to a fixed list of ~25 colors | Vision model, rules as cross-check |
| `color_family` | blue covers navy, denim, sky | Lookup |
| `pattern` | solid, striped, checked, floral, printed, graphic | Vision model |
| `material` | cotton, leather, steel, plastic | Rules, then vision model |
| `gender` | men, women, unisex, kids | Rules |
| `style`, `occasion` | sporty, formal, ethnic, party, daily | Vision model |
| `logo_brands` | ["nike"] | Vision model: brand logos visible in the image |
| `image_text` | "JUST DO IT" | Vision model: readable text on the product |
| `graphic` | "large white swoosh on left thigh" | Vision model |
| `caption` | "Blue slim-fit denim jeans with a white Nike swoosh on the pocket" | Vision model |

`logo_brands` is separate from `brand` on purpose. A no-name T-shirt with a Nike-style print has `brand: unknown` and `logo_brands: ["nike"]`. That separation is what lets "jeans with a Nike design" and "jeans by Nike" return different results.

### Category attributes (`attrs`)

Each of the 18 groups gets a short schema of 4–8 fields. Keeping them few is what makes the catalog filterable. The schema is part of the group's category profile ([11](11-query-cases-by-category.md)).

| Group | Fields |
|-------|--------|
| Laptops | processor family, RAM GB, storage GB, storage type, screen inches, GPU, weight class |
| Mobiles | RAM GB, storage GB, battery mAh, screen inches, 5G, main camera MP |
| Clothing | fit, sleeve, neck, length, fabric, wash care |
| Footwear | type, closure, sole, use (running, walking, formal) |
| Audio | form (in-ear, over-ear), wireless, noise cancelling, battery hours |
| Kitchen appliances | capacity, wattage, type |
| Books | author, genre, language, format, pages, year, plus `topics` and `audience` |
| Grocery | type, pack weight, pack count, unit price, diet (veg, vegan, sugar-free, jain), flavour |
| Digital goods | type, platform, licence length, device count, face value, delivery |
| Others | 4–5 fields each, defined when the group is profiled |

Three tags are written by the teacher model from text, not read from a picture:

- `topics`: what the product is about. A book titled "The Psychology of Money" gets `personal finance` and `investing`, which is how the query "money education books" finds it.
- `audience`: who it is for. Beginner or advanced, an age band, an exam.
- `best_for`: the use it suits. "Programming", "travel", "parents".

The teacher model is told to use only the title, description and feature bullets, and to return an empty list when unsure.

Numeric specs come from regex on the title and feature bullets ("16GB RAM", "512 GB SSD", "5000 mAh"). The vision model handles what only the picture shows.

### The vision tagging call

One call per product. The model receives the image, the title and the category, and must return JSON matching a fixed schema. Output is constrained to that schema so it always parses.

```json
{
  "colors": ["blue", "white"],
  "pattern": "graphic",
  "style": ["sporty", "casual"],
  "occasion": ["daily"],
  "logo_brands": ["nike"],
  "image_text": "",
  "graphic": "white swoosh logo on back pocket",
  "attrs": {"fit": "slim", "length": "full"},
  "caption": "Blue slim-fit denim jeans with a white Nike swoosh on the back pocket."
}
```

Model choice is an experiment, not a given. Candidates are the Qwen vision models that fit a T4 in 4-bit: Qwen3-VL (4B or 8B) and Qwen3.5 (4B or 9B, which are multimodal). The pilot is 500 products labelled by hand for color, pattern and logo. Pick the model with the best accuracy that finishes 100k inside the quota.

**Cheap fallback.** If quota runs out, SigLIP2 can score each image against text prompts ("a photo of a blue product", "a product with a visible Nike logo") in minutes. Quality is lower, especially for logos, but colors and patterns come out usable.

## S5 and S6: descriptions and review summaries

- **Books** (taken from Amazon Reviews 2023): keep the description and feature bullets as they are. Take the 20 most helpful reviews, and have the teacher model write a summary.
- **Every other product:** the India datasets carry no description or review text, and the ASIN join to Amazon Reviews 2023 matched about 1%, so it is not used. The teacher model writes a three-sentence description from the title, attributes and caption. It is told to use only those facts. The record is marked `text_source: generated`. No review summary is made, because there are no reviews to summarise. Inventing one would be fabrication.

Review summary shape:

```json
{
  "pros": ["comfortable for long walks", "true to size"],
  "cons": ["sole wears quickly"],
  "aspects": {"comfort": 4.5, "durability": 3.0, "value": 4.0},
  "best_for": ["daily walking"],
  "review_count_used": 20
}
```

This is what lets Qwen answer "is it good for daily running?" from stored fields, with no retrieval over raw reviews at request time.

## S7: what gets embedded

| Vector | Model | Input | Used for |
|--------|-------|-------|----------|
| `vec_txt` | Qwen3-Embedding-0.6B, cut to 512 dimensions | `title. brand. category. key attributes. caption. first 60 words of description` | Meaning match on text |
| `vec_img` | SigLIP2 base image encoder, 768 dimensions | The product image. Only where `has_image` is true and `image_role` is not `minimal`: about 80% of the catalog | Text-to-image search, image upload, "more like this" |
| Sparse | BM25 terms | Title, brand, model numbers, attribute values | Exact tokens: brands, model names, specs |

Two details matter:

- The text vector's input is a **fixed template**, not the raw title. Amazon titles are keyword-stuffed. A clean template gives cleaner vectors.
- SigLIP2 puts images and text in the same space. A text query encoded by its text encoder can be compared directly with image vectors. That is how "floral red dress" finds dresses that look floral and red even if the title never says so.

## S8: scores

Computed once, stored as numbers, used by the ranker.

- **Quality.** A Bayesian average of the rating, so a 5.0 from three ratings does not beat a 4.4 from 12,000: `(v × R + m × C) / (v + m)`, where `R` is the product's rating, `v` its rating count, `C` the category's mean rating, and `m` a prior weight (start at 50).
- **Popularity.** `log(1 + rating_count)`, scaled 0–1 within the category.
- **Value.** Quality relative to price percentile within the sub-category.
- **Discount.** `1 − price / MRP`, capped. Inflated MRPs are common, so this gets a small weight.
- **Unit price.** `price / pack weight` (or per piece), where a pack size was parsed. It answers "cheapest per kg" and is shown on grocery cards.

A product with no ₹ price gets no value, discount or unit-price score.

## S10: synthetic training and test data

Real user queries do not exist yet, so they are generated from the catalog and then checked.

1. **Template queries.** Combine attributes into phrasings: "{color} {category} under ₹{price}", "{brand} {category} for {occasion}". Fast, perfectly labelled, but unnatural.
2. **Model-written queries.** Give the teacher model a product and ask for five things a shopper might type to find it: short, long, vague, with a budget, and in Hinglish. More natural, labels need spot checks.
3. **Conversation turns.** Generate follow-ups against a previous result: "only Nike", "cheaper", "which is best for running", "more like the second one".
4. **Hand-written set.** About 300 queries you write yourself, including awkward ones. **This set is never used for training.** It is the honest test.

Each example carries: the query, the conversation state, the correct answer to every Laya question, the expected filters, and the product it came from (the positive for retrieval training).

## S11: fine-tuning tracks

Each track has a gate. A fine-tuned model ships only if it beats the untuned baseline on the hand-written set by the stated margin.

| Track | What changes | Data | Gate |
|-------|--------------|------|------|
| **Laya** (required) | Full fine-tune on our question pack, then temperature calibration | ~20–30k labelled decisions from S10 | Intent accuracy ≥ 90%, per-question targets in [05](05-laya-decision-layer.md) |
| **Text encoder** | LoRA or last-layers tuning of Qwen3-Embedding with in-batch and mined hard negatives | Query–product pairs from S10 | Recall@50 up ≥ 3 points over baseline, else keep baseline |
| **SigLIP2 text side** | Tune only the text encoder so existing image vectors stay valid | Query–image pairs | nDCG@10 on visual queries up ≥ 3 points |
| **Qwen LoRA** (last) | QLoRA on short grounded answers written by the teacher model | 2–5k curated examples | Only attempted if prompt-only Qwen fails the faithfulness or format targets in [06](06-qwen-language-layer.md) |

Tuning only the text side of SigLIP2 is deliberate. If the image encoder changed, all 100k image vectors would need recomputing. Freezing it means a new text encoder drops in with no re-indexing.

## Outputs

| Artifact | Size *(estimate)* | Consumed by |
|----------|-------------------|-------------|
| `catalog.parquet` (enriched records) | ~300 MB | Index build, catalog SQLite |
| `vec_txt.npy`, `vec_img.npy` | ~205 MB and ~246 MB as float32 (image vectors for ~80k products) | Index build |
| Qdrant snapshot | ~1 GB | Kaggle dataset, restored by the setup script |
| `catalog.sqlite` | ~400 MB | Kaggle dataset; detail lookups on the user's machine |
| Laya ONNX weights | ~0.4–1.7 GB by checkpoint and precision | Hugging Face model repo |
| Encoder ONNX weights | ~1.5–2.5 GB together | Hugging Face model repo |
| Qwen GGUF | ~0.5–1.3 GB by size | Upstream Hugging Face repo, pinned revision |
| Training and eval sets | Small | Fine-tunes, evaluation |
| Manifest (versions, row counts, checksums) | Tiny | Reproducibility |
