# 01 — Architecture

## The one rule

**Models decide and explain. The search engine finds.** No language model ever scans the catalog, invents a price, or chooses which products exist. Retrieval and ranking are deterministic code over precomputed data. Laya picks the path. Qwen writes the words. This is what keeps the system fast on an ordinary laptop CPU and keeps answers truthful.

## Two planes

Cartly is two separate systems that share a data format.

| | Offline plane | Online plane |
|---|---|---|
| When | Once, before launch, and again when the catalog changes | Every user request |
| Where | Laptop CPU and free Kaggle GPUs | The user's own machine (reference: i5-12500H laptop, 16 GB, no GPU) |
| Models | Large: a Qwen vision model, a Qwen teacher model, GPU encoders | Small: Laya, one small Qwen, two query encoders |
| Time budget | Hours | Milliseconds to a few seconds |
| Output | Enriched catalog, vectors, fine-tuned weights, a Qdrant snapshot | Product cards and a short answer |

Everything expensive happens offline. The online plane only encodes one short query, looks things up, and writes two sentences.

## Component map

```mermaid
flowchart TB
  subgraph Client["Browser on the same machine"]
    UI["Web app, served by the API<br/>search canvas, cards, voice, image drop"]
  end

  subgraph VM["The user's machine (127.0.0.1 only)"]
    API["FastAPI<br/>SSE stream, sessions, router"]
    RULES["Rule parser<br/>price, color, brand, size"]
    LAYA["Laya (ONNX)<br/>typed decisions"]
    ENC["Query encoders (ONNX)<br/>text + image"]
    QD[("Qdrant<br/>dense + sparse + payload")]
    RANK["Ranker<br/>features, diversity"]
    QWEN["Qwen (llama.cpp)<br/>explain, compare"]
    CAT[("Catalog file<br/>SQLite, full product detail")]
    DB[("Local SQLite<br/>history, preferences, feedback")]
  end

  subgraph Dist["Public downloads, at setup only"]
    HF["Hugging Face model repo<br/>ONNX weights"]
    KG["Kaggle dataset<br/>catalog, vectors"]
  end

  UI -- "HTTPS + SSE" --> API
  API --> RULES --> LAYA
  LAYA --> ENC --> QD --> RANK
  RANK -- "cards" --> API
  RANK --> QWEN -- "tokens" --> API
  RANK --> CAT
  API -. "async writes" .-> DB
  HF -. "setup script" .-> VM
  KG -. "setup script" .-> VM
```

## Who does what

| Component | Does | Never does |
|-----------|------|-----------|
| Rule parser | Extracts exact things from text: prices, colors, known brands, sizes, numbers, sort words | Guess intent |
| Laya | Answers a fixed set of typed questions about the message in one call: intent, what "it" refers to, whether the brand is a brand or a print, whether an explanation is wanted | Generate text, extract free-form spans |
| Query encoders | Turn the query text (or an uploaded image) into vectors | Run over the catalog at request time |
| Qdrant | Filtered hybrid search: text vectors, image vectors, keywords, structured filters | Hold user data |
| Ranker | Scores ~60 candidates with relevance, attribute match, rating, popularity, price fit, preferences. Enforces variety | Call a model by default |
| Qwen | Writes a short grounded note about the top results, compares products, answers questions about shown products. Rewrites unclear queries on the slow path | Search, filter, sort, or state facts not given to it |
| Catalog file | Returns full detail for a product ID: description, review summary, all attributes | Search |
| Local store | Stored conversations, preferences, feedback, in a SQLite file on the user's machine | Sit on the hot path, leave the machine |

## One request, start to finish

```mermaid
sequenceDiagram
  participant U as Browser
  participant A as API
  participant L as Rules + Laya
  participant S as Encoders + Qdrant + Ranker
  participant Q as Qwen

  U->>A: POST /turn (text, session id)
  A-->>U: status: understanding
  A->>L: parse + decide
  L-->>A: QueryPlan (intent, filters, weights)
  A-->>U: filters: [blue] [jeans] [Nike print]
  A-->>U: status: searching
  A->>S: hybrid search + rank
  S-->>A: top 12 products
  A-->>U: cards (first useful result)
  A->>Q: compact facts of top 4 + user need
  Q-->>U: tokens (streamed note)
  A-->>U: suggestions, done
  A->>A: save turn (async)
```

The browser receives named events, not one blob. Each event is something the interface can animate, so the wait reads as progress. The event list is the contract between backend and frontend:

| Event | Payload | Typical arrival *(estimate)* |
|-------|---------|------------------------------|
| `status` | Stage name: understanding, searching, ranking, writing | Immediately, then per stage |
| `filters` | The constraints we understood, as chips | ~0.3–0.6 s |
| `cards` | Up to 12 products with image URL, price, rating, link, match reasons | ~0.5–1.0 s |
| `note` | Qwen's text, token by token | Starts ~2–3 s |
| `suggestions` | 3–4 follow-up chips | After the note |
| `done` | Timings per stage | End |

## Routing: not every message needs every model

Laya's `intent` answer picks one of these paths.

| Intent | Example | Path | Qwen called? |
|--------|---------|------|--------------|
| New search | "black running shoes under ₹3,000" | Parse → search → rank → cards → note | Yes, short note |
| Refine | "only Nike", "cheaper ones" | Update saved filters → search → cards | No |
| Sort or page | "sort by rating", "show more" | Reorder or page the saved result set | No |
| Similar to | "more like the second one but blue" | Use that product's vectors as the query | Optional |
| Product question | "is the first one good for daily running?" | Load that product's facts and review summary → Qwen | Yes |
| Compare | "which of these has the best battery?" | Load facts of shown products → Qwen | Yes |
| Chitchat | "hi", "what can you do" | Canned reply chosen by code. Never free-written, so conversation cannot drift off topic | No |
| Out of scope | "write my essay" | Canned redirect | No |
| Unclear (low confidence) | "something nice" | Ask with clarifying chips, or Qwen rewrites the query into a schema-constrained search string | Sometimes |

Guardrails, privacy and abuse limits are collected in [12](12-guardrails.md).

Roughly half of follow-up turns should end without Qwen. That is the single biggest latency saving in the design.

## Worked example

Query: **"similar blue jeans having nike design"**, sent after the user tapped a pair of jeans.

1. **Rules** find `color = blue`, `category = jeans`, the brand token `nike`, and the cue words "similar" and "design".
2. **Laya** answers: intent is *similar to*; the reference is the product in focus; the brand's role is *logo or print on the item*, not the manufacturer; the query is about appearance.
3. **Plan.** Hard filter: category is jeans. Soft filter: color is blue. Nike is *not* a hard brand filter. It becomes a boost on three fields: `logo_brands` (from offline image tagging), text seen in the image, and brand. Because the query is visual, the image vector gets the highest fusion weight.
4. **Search.** Three lists come back from Qdrant: nearest to the focused product's image vector blended with the text "blue jeans with nike logo print", nearest by text meaning, and keyword matches for "nike jeans blue". They are fused into ~60 candidates.
5. **Rank.** Candidates with a detected Nike logo rise. Top 12 become cards, each with reasons like "blue · Nike logo detected · 4.2★".
6. **If nothing has a Nike logo,** the plan relaxes one step and the interface says so: "No Nike-print jeans found. Showing blue jeans with sporty logo prints."
7. **Qwen** writes one or two sentences about the top picks using only the fields it was handed.

This query only works because the offline pipeline looked at every product image in advance and recorded what logos and prints are visible. See [03](03-offline-feature-pipeline.md).

## A second worked query: no image involved

**"money education books"**

1. **Rules** find `category = books`. That loads the books category profile, whose image role is `minimal`: image weight zero.
2. **Laya** answers: intent is `new_search`, no reference, no brand, specificity is low-to-medium.
3. **Plan.** Hard filter: category is books. Search text: "money education". Weights: text 0.6, keyword 0.4, image 0. The image-text encoder is not run.
4. **Search.** The text vector matches books described as "personal finance", "investing" or "financial literacy", even though none of those words were typed. The offline `topics` tag makes the match stronger. The keyword list adds books with "money" in the title.
5. **Rank.** For books, popularity counts more and at most two books per author appear.
6. **Cards** show a cover where one exists and a drawn title tile where it does not. Chips offer "for beginners", "India-specific", "Hindi".
7. **Qwen** writes who each of the top books is for.

The same code ran as for the jeans query. Only the profile differed. The full list of cases per group is in [11](11-query-cases-by-category.md).

## Data stores

| Store | Location | Holds | Why there |
|-------|----------|-------|-----------|
| Qdrant | User's machine, Docker | Vectors, filterable fields, card fields for 100k products | One local round trip returns ready-to-show cards |
| Catalog SQLite | User's machine, read-only file | Full product records keyed by ASIN | Detail lookups with no network hop |
| Session cache | API process memory | Current filters, shown products, focus product per conversation | Follow-ups must not wait on a remote database |
| Local SQLite | User's machine, `data/app/cartly.db` | Saved conversations, preferences, feedback | No login and no outside service; user data never leaves the machine |
| Hugging Face model repo and Kaggle dataset | Public, managed | ONNX weights; catalog, vectors and snapshot | Versioned artifacts the setup script downloads once, see [08](08-deployment.md) |

## Proposed repository layout

```
cartly/
  docs/                 planning docs (this folder)
  pipeline/             offline plane: one module per stage, resumable
  notebooks/            Kaggle notebooks: tagging, embedding, fine-tuning
  backend/
    app/api/            FastAPI routes, SSE
    app/understand/     rule parser, Laya client, query plan
    app/retrieve/       encoders, Qdrant queries, ranker
    app/generate/       Qwen client, prompts, grounding checks
    app/memory/         session state, local SQLite writes
  eval/                 gold queries, metrics, benchmark scripts
  deploy/               docker compose file for Qdrant
  scripts/              setup, start and doctor scripts, offline jobs
  frontend/             web app, served by the API
```

## Invariants

These hold in every phase. Breaking one needs a written reason.

1. Product cards never wait for Qwen.
2. Every fact Qwen states is present in the fields it was given.
3. No remote call sits between receiving a query and sending cards.
4. Every stage reports its own duration.
5. Any model can be swapped without touching the others. Laya, Qwen and each encoder sit behind a small interface.
6. If a model is down or slow, the system degrades to search-only instead of failing.
