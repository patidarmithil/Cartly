# 04 — Retrieval and Ranking

How a message becomes twelve good products, in four steps: **plan → search → rank → relax if needed.**

## Step 1: the query plan

The understanding layer (rules plus Laya, see [05](05-laya-decision-layer.md)) turns free text into one structured object. Everything downstream reads only this.

```json
{
  "intent": "similar_to",
  "search_text": "blue jeans with nike logo print",
  "hard_filters": {"category_l2": ["jeans"]},
  "soft_filters": {"color_family": ["blue"]},
  "boosts": {"logo_brands": ["nike"], "brand": ["nike"]},
  "exclude": {},
  "profile": "mens_clothing",
  "price": {"max_inr": null, "min_inr": null},
  "anchor": {"asin": "B0XXXXXXX", "use": "image"},
  "weights": {"img": 0.5, "txt": 0.3, "sparse": 0.2},
  "sort": "relevance",
  "page": 1
}
```

| Field | Meaning |
|-------|---------|
| `hard_filters` | Must match. A product outside these is never shown |
| `soft_filters` | Should match. Applied as filters first, dropped during relaxation |
| `boosts` | Raise the score when present. Never exclude |
| `exclude` | Must not match. Filled by negation: "not leather", "without sugar" |
| `profile` | The category profile in use. It sets default weights, which lists run, and what slots mean. See [11](11-query-cases-by-category.md) |
| `anchor` | A product or uploaded image the query is "similar to". The product may be one on screen or one the user named |
| `weights` | How much each search list counts in fusion |

**Hard versus soft is the most important judgement in the plan.** A stated budget is hard. A category is hard. A color is soft, because sellers label colors inconsistently and the image vector already captures it. A brand is hard when the user means the manufacturer and a boost when they mean a logo or print.

## Step 2: the index

One Qdrant collection, `products`, with 100k points. Each point is one product.

| Part | Content | Settings |
|------|---------|----------|
| Named vector `txt` | Qwen3-Embedding text vector, 512 dimensions | Cosine. HNSW. Stored as int8 in RAM, original on disk for rescoring |
| Named vector `img` | SigLIP2 image vector, 768 dimensions. **Absent** on products with no image and on `minimal` groups (books, grocery, digital goods) | Same |
| Sparse vector `kw` | BM25 term weights | Inverse document frequency applied by Qdrant |
| Indexed payload | `category_l1`, `category_l2`, `brand`, `gender`, `color_family`, `pattern`, `logo_brands`, `topics`, `audience`, `has_image`, `price_inr`, `unit_price`, `rating`, `rating_count`, `quality_score`, selected `attrs` | Keyword and range indexes |
| Card payload | `title`, `image_url`, `url`, `mrp_inr`, `discount_pct`, `caption` | Not indexed, returned with results |

Size check: about 80,000 products carry an image vector. 80,000 × 768 × 4 bytes is about 246 MB at full precision, and 100,000 × 512 × 4 is about 205 MB for text vectors. Stored as int8 they take about 61 MB and 51 MB in RAM. The full-precision copies stay on disk and are read only to rescore the final few dozen. The whole collection should run in well under 1 GB of memory.

A point that lacks the `img` vector is simply never returned by the image search list. It is still returned by the text and keyword lists. Qdrant allows a point to carry only some of a collection's named vectors; confirm this on the pinned version in Phase 4 before relying on it.

## Step 3: hybrid search

Three searches run inside one Qdrant request, all under the same filter, and are fused.

```mermaid
flowchart LR
  Q["Query plan"] --> T["txt search<br/>top 100"]
  Q --> I["img search<br/>top 100"]
  Q --> K["keyword search<br/>top 100"]
  T --> F["Weighted RRF fusion"]
  I --> F
  K --> F
  F --> C["~60 candidates"]
  C --> R["Ranker"] --> O["Top 12 cards"]
```

| List | Query side | Finds |
|------|-----------|-------|
| `txt` | Query text through Qwen3-Embedding | Products whose description means the same thing: "shoes for long walks" matches "cushioned walking sneakers" |
| `img` | Query text through SigLIP2's text encoder, or an anchor image vector | Products that *look* like the query, whatever the title says |
| `kw` | Query tokens as sparse terms | Exact matches: "i5-12500H", "boAt", "Redmi Note 13" |

**Fusion** uses Reciprocal Rank Fusion: each product scores `weight / (60 + rank)` in every list it appears in, and the scores are summed. It uses positions only, so the three lists do not need comparable score scales.

**Weights move with the query.** Laya's `visual_intent` answer and a few rule signals pick a preset.

| Query type | Example | img | txt | kw |
|------------|---------|-----|-----|-----|
| Visual | "floral red dress", "jeans with nike print" | 0.5 | 0.3 | 0.2 |
| Spec-heavy | "16GB RAM i5 laptop under 60000" | 0.1 | 0.4 | 0.5 |
| Use-case | "shoes for daily running" | 0.2 | 0.6 | 0.2 |
| Text-only | "money education books", "sugar free biscuits" | 0 | 0.6 | 0.4 |
| Known item | "Atomic Habits", "Redmi Note 13 Pro" | 0 | 0.3 | 0.7 |
| Default | anything else | 0.3 | 0.45 | 0.25 |

These presets are starting values. Phase 8 tunes them on the gold set.

**The category profile sets the starting preset.** Each of the 18 groups has a default in its profile ([11](11-query-cases-by-category.md)). Laya's `visual_intent` and the rule signals then move it. When the image weight is zero, the image list is not requested and the SigLIP2 text encoder does not run for that query.

**Known items.** A short query that scores very high on the keyword list for one product, and much lower for the next, is a title or a model name. That product goes first, its other formats or pack sizes collapse into the same card, and close alternatives follow.

### Sketch of the request

Illustrative only. It shows the shape of the call and has not been run.

```python
client.query_points(
    collection_name="products",
    prefetch=[
        Prefetch(query=txt_vec, using="txt", limit=100, filter=flt),
        Prefetch(query=img_vec, using="img", limit=100, filter=flt),
        Prefetch(query=sparse_q, using="kw", limit=100, filter=flt),
    ],
    query=FusionQuery(fusion=Fusion.RRF),
    limit=60,
    with_payload=True,
)
```

Qdrant's built-in fusion is unweighted. For weighted fusion, fetch the three lists in one batch call and fuse them in a few lines of Python. At 300 items that costs well under a millisecond.

## Special query types

**More like this.** The anchor product's stored `img` and `txt` vectors are the query. No encoder runs at all, so this is the fastest path in the system.

**Like a named item** ("books like Rich Dad Poor Dad"). The anchor is not on screen. A keyword search finds the named product first; then its stored vectors are the query and the product itself is excluded. If nothing matches the name with confidence, the name is used as plain search text and the reply says the exact item was not found.

**Similar, but changed** ("like this, but in blue"). Blend the anchor's image vector with the SigLIP2 text vector of the change, then renormalise: `q = normalise(0.6 × anchor_img + 0.4 × text_vec)`. Add the change as a soft filter (`color_family = blue`). The blend ratio is tunable.

For groups with no image vectors, "more like this" uses the text vector plus shared `topics`, author or brand.

**Image upload.** Only products with an image vector can match, so a photo of a book cover or a food pack finds nothing useful. The reply says so and asks for the name instead. The browser shrinks the image. The VM encodes it with the SigLIP2 image encoder and searches `img`. If the user also typed text, it is handled exactly like "similar, but changed". Category is predicted from the top results' majority category and offered as a chip the user can remove.

**Voice.** The browser converts speech to text. From there it is a text query. The backend does not know the difference.

## Step 4: ranking

The ~60 fused candidates are rescored with a weighted sum of features that are already stored, so this is arithmetic, not inference.

```
score = 0.45 × relevance        fused search score, scaled 0–1
      + 0.20 × attribute_match  share of soft filters and boosts satisfied
      + 0.12 × quality          Bayesian rating
      + 0.08 × popularity       log rating count
      + 0.08 × price_fit        closeness to the budget, or value score
      + 0.07 × preference       match with saved user preferences
      − penalties               missing image, near-duplicate, generated-only text
```

| Feature | Detail |
|---------|--------|
| `attribute_match` | A logo boost confirmed by both the vision tag and the title counts more than one confirmed by one source |
| `price_fit` | With a budget: 1.0 inside it, falling off just above it, 0 far above. Products at 60–100% of budget rank above very cheap ones, because "under ₹3,000" rarely means "₹299" |
| `preference` | Logged-in users only: liked brands, usual sizes, gender, price band |
| Penalties | Small, so they break ties instead of burying products. The missing-image penalty applies only in `visual` groups. In `minimal` groups it is zero |
| Profile changes | Books: popularity counts more, at most two per author. Grocery: unit-price fit replaces price fit, at most two per brand |
| No ₹ price | Hidden whenever a budget is stated. Otherwise ranked with a neutral price fit and shown with "see price on Amazon" |

The weights start hand-set. Once the evaluation set exists they are fitted, first by grid search and optionally by a small learning-to-rank model. The weights live in a config file, not in code.

**Variety.** After scoring, walk down the list and skip a product if the top 12 already contain three from the same brand, or one that is a near-duplicate by image vector. Without this, one seller's color variants fill the screen.

**Match reasons.** Each card carries up to three short reasons built from the features that fired: "blue", "Nike logo detected", "4.3★ from 12k ratings", "within budget". These are generated by code, are always true, and are shown before Qwen writes anything.

## Relaxation: never return nothing

If fewer than six products survive, relax one step and search again. Each step is recorded so the interface can say what changed.

| Step | Action | Message shown |
|------|--------|---------------|
| 0 | Hard and soft filters applied | — |
| 1 | Widen color to its family (blue covers navy and denim) | — |
| 2 | Drop soft filters, keep them as boosts | "Showing close matches" |
| 3 | Raise the budget by 15% | "A few are slightly over ₹3,000" |
| 4 | Move category up one level (jeans to men's bottomwear) | "No exact matches. Showing similar items" |
| 5 | Drop everything but category and rank by relevance | "Closest we have" |

Hard filters the user stated outright (budget, gender) are relaxed last and always announced. Silent relaxation of a stated budget destroys trust.

## Follow-ups without searching again

The session keeps the last plan and the last 60 candidates. Many follow-ups never touch the encoders:

| Follow-up | Handled by |
|-----------|-----------|
| "sort by rating", "cheapest first" | Re-sort the saved 60 |
| "show more" | Next page of the saved 60, then a new search with an offset |
| "only Nike", "under 2000" | Add a filter to the saved plan and run the Qdrant query again with cached vectors |
| "remove the color filter" | Drop it from the plan and run again |
| "which is best rated?" | Read from saved results. Qwen writes one line, or code answers directly |

## Why Qdrant

| | Qdrant | Postgres + pgvector | FAISS in-process |
|---|--------|---------------------|------------------|
| Filter during vector search | Yes, built into the graph traversal | Works, weaker on selective filters | Manual pre- or post-filtering |
| Several vectors per product | Named vectors | Several columns and indexes | Several indexes kept in sync by hand |
| Keyword search in the same query | Sparse vectors | Full-text search, fused by hand | None |
| Memory saving | int8 and binary quantization with rescoring | Half-precision vectors | Product quantization, manual |
| Runs on ARM in small memory | Yes | Yes | Yes |
| Operational cost | One extra container | None if Postgres is already there | None |

Qdrant is chosen because this project's core claim is filtered, multi-vector, hybrid search, and it does that natively. pgvector is the fallback if running one more service on the VM proves painful. At 100k products either would be fast enough. The difference is how much fusion and filtering code we write ourselves.

## What gets measured

Recall@50 of each list alone and fused, nDCG@10 after ranking, the share of queries needing relaxation, and time per step. Targets are in [09](09-evaluation-and-phases.md).
