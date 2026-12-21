<p align="center">
  <img src="docs/assets/cartly-logo.png" alt="Cartly logo" width="160">
</p>

<h1 align="center">Cartly</h1>

<p align="center"><b>Shop the way you talk.</b> A conversational product search over about 95,000 Amazon India
products that runs entirely on your own laptop: no cloud, no accounts, no GPU.</p>

<p align="center">
  <a href="https://huggingface.co/mithil77/cartly-models">Models on Hugging Face</a> ·
  <a href="https://www.kaggle.com/datasets/mithilpatidar/cartly-catalog">Catalog on Kaggle</a> ·
  <a href="docs/README.md">Design docs</a> ·
  <a href="docs/Cartly-Architecture-Notes.pdf">Architecture notes (PDF)</a>
</p>

## At a glance

| | |
|---|---|
| **What** | Type what you want in English or Hinglish; get 12 ranked products, the filters Cartly understood, and a short checked note comparing the top picks |
| **Stack** | FastAPI, Qdrant (hybrid text + image + keyword search), a fine-tuned Laya model for intent, Qwen3-0.6B via llama.cpp for the note, ONNX encoders |
| **Runs on** | Windows 10/11 laptop CPU, 8 GB RAM (lite) or 16 GB (full). Docker Desktop for Qdrant |
| **Quality** | nDCG@10 of 0.810 on 330 hand-written queries, up from 0.505 for keyword search alone |
| **Speed** | About 20–30 ms search plus about 150 ms intent; the note streams in after the cards |

## What it looks like

The page is served at http://127.0.0.1:8000. A sketch of one search (no screenshot yet):

```
┌────────────────────────────────────────────────────────────────────────────────┐
│ cartly                                                       Theme: system     │
├────────────────────────────────────────────────────────────────────────────────┤
│  🔍  red saree for wedding under 3000                                   [ → ]  │
│                                                                                │
│  Filters:  [category: sarees]  [colour: red]  [occasion: wedding]  [≤ ₹3,000]  │
│  Trail:    red saree for wedding under 3000                                    │
│                                                                                │
│  Note: The top two are red silk-blend Banarasi sarees with zari borders; the   │
│        third is lighter georgette and the cheapest at ₹1,299.                  │
│                                                                                │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ │
│  │  image   │ │  image   │ │  image   │ │  image   │ │  image   │ │  image   │ │
│  │ Banarasi │ │ Kanjivar │ │ Georgette│ │ Art silk │ │ Banarasi │ │ Chiffon  │ │
│  │ ₹2,499   │ │ ₹2,899   │ │ ₹1,299   │ │ ₹1,799   │ │ ₹2,150   │ │ ₹999     │ │
│  │ ★ 4.3    │ │ ★ 4.1    │ │ ★ 4.4    │ │ ★ 4.0    │ │ ★ 4.2    │ │ ★ 3.9    │ │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘ │
│                    ... six more cards (12 in all) ...                          │
│                                                                                │
│  Try next:  [only silk]  [cheaper]  [with blouse piece]  [show more]           │
│  Timing:    understand 148 ms · search 24 ms · rank 9 ms · note 2.1 s          │
└────────────────────────────────────────────────────────────────────────────────┘
```

The products, prices and timings above are illustrative, not real output.

## Quick start

```powershell
git clone https://github.com/patidarmithil/Cartly.git
cd Cartly
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python scripts/setup.py --profile lite      # needs Docker Desktop running and a Kaggle token, see below
python scripts/start.py --profile lite     # opens http://127.0.0.1:8000
```

The full steps, sizes and troubleshooting are in [Install and run](#install-and-run).

## About

Cartly is a shopping search you talk to. You type what you want the way you would say it to a shop assistant,
in English or Hinglish ("red saree for a wedding under 3000", "isme blue wale dikhao", "phone under 15000 with a
good camera"). It shows twelve products from an Amazon India catalog of about 95,000 items, the filters it
understood, and a short note on how the top picks differ. You can then narrow down ("only cotton", "cheaper"),
ask for more like one product, or search with a photo.

Everything runs on your own computer. There are no accounts and no cloud calls; your searches and history stay in
a local file. The models and the catalog are downloaded once, from Hugging Face and Kaggle.

- [What it does](#what-it-does)
- [How it works](#how-it-works)
- [Install and run](#install-and-run)
- [Using it](#using-it)
- [Troubleshooting](#troubleshooting)
- [What is in this repository](#what-is-in-this-repository)
- [For developers](#for-developers)
- [How well it works](#how-well-it-works)
- [Data, models and licences](#data-models-and-licences)
- [Status and known limits](#status-and-known-limits)

## What it does

| You say | Cartly does |
|---|---|
| `red saree for wedding` | Finds sarees, prefers red ones and wedding wear, and shows the filters it used |
| `running shoes for men under 3000` | Keeps the budget as a hard limit, uses gender and type as filters, ranks by fit, rating and price |
| `only yellow ones`, `inse thoda sasta dikhao` | Refines the last search instead of starting over |
| "More like this" on a product | Searches for products that look and read like that one |
| A photo | Finds products that look like it |
| `phone under 15000 with best camera` | Shows phones, not phone covers: accessories are kept out of a device search |
| `which one has the bigger battery?` | Answers from the products on screen, using only facts in the catalog |
| `hi`, `what's the weather` | Replies briefly and steers back to shopping |

It covers 18 product groups: women's, men's and kids' clothing, footwear, bags and watches, jewellery, beauty,
mobiles, laptops, audio, TVs and cameras, home and kitchen, sports, toys, car and bike, stationery, grocery and
digital goods.

## How it works

Cartly has two halves. The **offline half** ran once, on free Kaggle GPUs, and turned raw product listings into a
searchable catalog. The **online half** runs on your laptop for every message, with no GPU and no internet.

### The big picture

```mermaid
flowchart LR
    subgraph OFFLINE["Offline: built once on Kaggle GPUs"]
        direction TB
        RAW["Raw Amazon India listings<br/>(Kaggle CSVs, ~2 GB)"] --> CLEAN["Clean, de-duplicate,<br/>pick ~95k products"]
        CLEAN --> TAG["Big Qwen models tag<br/>images and text,<br/>write descriptions"]
        TAG --> EMB["Encode every product:<br/>Qwen3-Embedding (text)<br/>SigLIP2 (image)"]
        EMB --> CAT[("Catalog + vectors<br/>published on Kaggle")]
        SYN["Synthetic + hand-labelled<br/>queries"] --> FT["Fine-tune Laya<br/>decision heads"]
        FT --> W[("Model weights<br/>published on Hugging Face")]
    end

    subgraph ONLINE["Online: on your laptop, per message"]
        direction TB
        U(["You type a message"]) --> UND["1 Understand<br/>rules + Laya"]
        UND --> SRCH["2 Search<br/>Qdrant hybrid"]
        SRCH --> RANK["3 Rank<br/>+ variety"]
        RANK --> EXP["4 Explain<br/>small Qwen + checker"]
        EXP --> PAGE(["12 cards, filters,<br/>a short note"])
    end

    CAT -. "setup.py downloads" .-> SRCH
    W -. "setup.py downloads" .-> UND
```

### One message, step by step

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant API as FastAPI server
    participant Rules as Rule parser
    participant Laya as Laya heads (ONNX)
    participant Q as Qdrant
    participant R as Ranker
    participant Qwen as Qwen3-0.6B (llama-server)

    User->>API: "red saree for wedding under 3000"
    API->>Rules: extract price, colour, brand, size, category
    Rules-->>API: colour=red, category=sarees, price≤3000 (~3 ms)
    API->>Laya: state JSON (message + session)
    Laya-->>API: intent=new_search, visual_intent=high, budget=strict (~60-150 ms)
    Note over API: Rules + Laya answers = search plan
    API->>Q: text vector + image vector + BM25 keywords, with filters
    Q-->>API: three candidate lists, merged by category weights (~25 ms)
    API->>R: ~60 candidates
    R-->>API: top 12, spread across brands and looks
    API-->>User: stream filters + 12 cards
    API->>Qwen: facts of top 4 + restated need
    Qwen-->>API: two-sentence note
    Note over API: every price, rating and name checked against catalog facts
    API-->>User: stream the checked note
```

The page streams events (`filters`, `cards`, `note`, `suggestions`), so products show up before the note is
written.

### The models and what each one does

| Model | Job | Where it runs | Size | Weights |
|---|---|---|---|---|
| **Rule parser** (code, not a model) | Exact facts: prices, colours, brands, sizes, specs | API process | — | in this repo |
| **Laya heads** (fine-tuned mmBERT-base) | Judgement: what the user means | API process, ONNX Runtime | ~1.1 GB | [`mithil77/cartly-models`](https://huggingface.co/mithil77/cartly-models) |
| **Qwen3-Embedding-0.6B** | Turns the query's meaning into a vector | API process, ONNX (8-bit) | ~1.0 GB | same repo |
| **SigLIP2 base** | Turns the query (or a photo) into an image-space vector | API process, ONNX / PyTorch | ~1.0 GB | same repo + Google's |
| **BM25** | Exact word matches | Qdrant | — | built from the catalog |
| **Qwen3-0.6B** (GGUF Q4_K_M) | Writes the short note and answers questions about shown products | `llama-server`, 2 threads | ~0.4 GB | [`unsloth/Qwen3-0.6B-GGUF`](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF) |

### Laya: the decision layer

Rules can read the word *Nike*, but only judgement can tell whether "blue jeans with nike design" means jeans
*made by* Nike or jeans with a Nike-style *print*. That judgement is Laya's job.

[Laya](https://github.com/NandhaKishorM/laya) is a decision model: it reads a state and answers fixed questions
with calibrated probabilities. It never writes text. Cartly fine-tuned the multilingual checkpoint and then
replaced Laya's per-question passes with **one-pass heads**: the encoder reads the message once, and each
question gets its own small head on top. That cut a turn from about 2 s to about 60–90 ms on two laptop cores.

```mermaid
flowchart TB
    S["State JSON<br/>message + last filters + what is on screen"] --> ENC["mmBERT-base encoder<br/>(fine-tuned as Laya, ~322M params)<br/>reads the state ONCE"]
    ENC --> H1["intent<br/>new_search · refine · sort · similar_to ·<br/>product_question · compare · chitchat · out_of_scope"]
    ENC --> H2["reference<br/>what 'it' / 'these' points to"]
    ENC --> H3["brand_role<br/>made_by · logo_on_item · compared_against"]
    ENC --> H4["visual_intent<br/>does the look matter?"]
    ENC --> H5["needs_explanation<br/>wants advice, not just a list?"]
    ENC --> H6["budget_strictness 0-3<br/>specificity 0-3"]
    ENC --> H7["category_l1<br/>18 groups + unclear<br/>(only if rules found none)"]
    H1 & H2 & H3 & H4 & H5 & H6 & H7 --> CAL["Temperature calibration<br/>per question"]
    CAL --> ROUTE{"intent confidence"}
    ROUTE -- "high" --> GO["Follow the plan"]
    ROUTE -- "medium" --> SAFE["Safe variant: new search,<br/>old filters kept as soft"]
    ROUTE -- "low" --> SLOW["Qwen rewrites the message,<br/>rules + Laya run once more"]
```

Each head is an attention pooling layer plus a linear layer over the shared hidden states. On the held-out
calibration set the heads score 98% on `intent`, 99% on `reference`, `brand_role` and `visual_intent`, and 86% on
`category_l1` (which is asked only when the rules found no category). If
Laya is missing or slow, the rule parser alone still produces a usable plan.

Three Laya checkpoints are published in [`mithil77/cartly-models`](https://huggingface.co/mithil77/cartly-models)
under `models/laya/`:

| Folder | What it is | Used by the app |
|---|---|---|
| `models/laya/heads/` | The shipped one-pass heads on the multilingual encoder (PyTorch) | Exported to ONNX (`models/onnx/laya/`), which is what the app loads |
| `models/laya/ml-base/` | Full Laya fine-tune on `laya-multilingual` (mmBERT-base) | No; kept for retraining and comparison |
| `models/laya/en-base/` | Full Laya fine-tune on English `laya` (ModernBERT-large) | No; English only. The multilingual heads came within 2.2 intent points of it, so Cartly ships multilingual |

Each folder holds the weights, tokenizer, training log and dev/calibration predictions. Training ran on Kaggle
(`scripts/kaggle/s54_*`, `s55_*`); the design is in [docs/05](docs/05-laya-decision-layer.md).

### Qwen: the language layer

Qwen is used at two sizes. **Offline**, larger Qwen models on Kaggle GPUs read product images, wrote attributes,
captions and descriptions, and generated training queries. **Online**, a small Qwen3-0.6B runs on your CPU
through llama.cpp and writes only a few sentences per turn.

```mermaid
flowchart LR
    P["Top 4 products"] --> F["Code trims facts:<br/>short title, price, rating,<br/>3 attributes, 1 pro, 1 con"]
    N["Search plan"] --> NEED["Code restates the need<br/>(no chat history in prompt)"]
    F & NEED --> PR["Prompt under 500 tokens<br/>fixed cached prefix"]
    PR --> QW["Qwen3-0.6B Q4_K_M<br/>thinking off, 60-token cap"]
    QW --> CHK{"Checker: every number<br/>and name in the facts?"}
    CHK -- "yes" --> SHOW["Show the sentence"]
    CHK -- "no" --> DROP["Drop the sentence;<br/>fall back to a template"]
```

Small models invent details, so Qwen is never trusted alone: it sees only facts about products already on
screen, and code checks every price, rating and product name in its output before it is shown. Qwen is skipped
entirely for chitchat, sorting, paging and "more like this", where code-built replies are faster and safer. The
design is in [docs/06](docs/06-qwen-language-layer.md).

### In words

1. **Understand.** A rule parser reads prices, brands, colours, sizes and categories from the message. A
   fine-tuned [Laya](https://huggingface.co/convaiinnovations/laya-multilingual) model then answers a few
   questions about it in one pass: is this a new search or a refinement, does "Nike" mean the maker or a logo on
   the shirt, is the budget strict, does the look matter. Together they make a search plan. If Laya is slow or
   missing, the rules alone still work.
2. **Search.** The plan runs three searches at once in [Qdrant](https://qdrant.tech): the message's meaning
   (Qwen3-Embedding text vectors), its look (SigLIP2 image vectors, so "floral red dress" finds dresses that look
   floral even when the title does not say so) and its exact words (BM25 keywords). The three lists are merged
   with weights that depend on the category: looks matter for sarees, specs for laptops. If too few products
   survive the filters, they are relaxed one step at a time and the page says what changed.
3. **Rank.** About 60 candidates are scored on relevance, how many of the asked attributes they match, review
   quality, popularity and price fit. The page is then spread out so one brand or one near-identical photo does
   not fill it.
4. **Explain.** A small Qwen model (Qwen3-0.6B, run by llama.cpp) writes a two-sentence note comparing the top
   picks. Every sentence is checked against the catalog facts before it is shown. If Qwen is not running, a
   template headline is shown instead.

The full design is in [docs/01-architecture.md](docs/01-architecture.md), with one document per part in
[docs/](docs/README.md).

## Install and run

### What you need

| | Lite (about 9,400 products) | Full (about 95,000 products) |
|---|---|---|
| RAM | 8 GB | 16 GB |
| Free disk, including Python packages | about 10 GB | about 12 GB |
| CPU | Any 64-bit x86 CPU; no GPU needed | same |

- **Windows 10 or 11** is the tested platform. macOS on Apple Silicon and Linux should work but are not tested.
- **Python 3.13** ([python.org](https://www.python.org/downloads/)), **Git**, and
  **[Docker Desktop](https://www.docker.com/products/docker-desktop/)** (Qdrant runs in a container).
- A free **Kaggle account**: Kaggle asks for an API token even to download public datasets.

The RAM and disk figures are estimates until the fresh-clone test on the reference laptop (i5-12500H, 16 GB).

### 1. Get the code and the Python packages

```bash
git clone https://github.com/patidarmithil/Cartly.git
cd Cartly
python -m venv .venv
```

Activate the environment: `.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on macOS or Linux.
Then install the packages:

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

The extra index gives the CPU build of PyTorch, which is much smaller than the default one.

### 2. Add your Kaggle token

Sign in at [kaggle.com](https://www.kaggle.com), open **Settings**, click **Create New Token**, and save the
downloaded `kaggle.json` here:

- Windows: `C:\Users\<you>\.kaggle\kaggle.json`
- macOS or Linux: `~/.kaggle/kaggle.json`

### 3. Download the models and the catalog

Start Docker Desktop and wait until it says it is running. Then:

```bash
python scripts/setup.py --profile lite
```

Use `--profile full` for the whole catalog. Setup runs six steps and prints each one:

| Step | What it downloads or does | Size |
|---|---|---|
| `models` | Cartly's models from [Hugging Face `mithil77/cartly-models`](https://huggingface.co/mithil77/cartly-models) | 3.5 GB |
| `catalog` | The catalog and its vectors from [Kaggle `mithilpatidar/cartly-catalog`](https://www.kaggle.com/datasets/mithilpatidar/cartly-catalog) | 30 MB lite, 270 MB full |
| `upstream` | Tokenizers and SigLIP2's image model from their own Hugging Face repositories | 1.5 GB |
| `qwen` | The Qwen3-0.6B language model (GGUF) | 0.4 GB |
| `llama` | The `llama-server` program for your platform, from the llama.cpp releases | 50 MB |
| `qdrant` | Starts Qdrant in Docker and loads the catalog into it | a few minutes |

Every Cartly file is checked against `release/manifest.json`. If setup stops halfway (a dropped connection, a
closed laptop), run the same command again: finished files are skipped. To run only some steps, use for example
`python scripts/setup.py --profile lite --only catalog,qdrant`.

### 4. Start Cartly

```bash
python scripts/start.py --profile lite
```

This starts Qdrant, the Qwen server and the app, waits for the models to load (about a minute and a half), and
opens http://127.0.0.1:8000 in your browser. Press **Ctrl+C** in the terminal to stop the app and Qwen. Qdrant
keeps running in Docker; stop it with `docker compose -p cartly down`.

`--no-qwen` starts without the language model (searches still work, the note is a template), and `--no-browser`
does not open the browser. Everything listens on `127.0.0.1` only, so nothing is reachable from other computers.

### 5. Check the install

```bash
python scripts/doctor.py --profile lite
```

It checks the files, Qdrant and its collection, the Qwen server, the app and memory use, then runs ten test
searches and prints their timings. Add `--hash` to also verify every file's checksum (slow).

## Using it

Type a sentence and press Enter. Budgets ("under 2000", "20 hazaar tak"), brands, colours, sizes, materials,
occasions and who it is for are all understood. Above the results you see the filters the search used and the
trail of refinements; under them, follow-up suggestions you can click, and a strip with the time each step took.

To refine, type what to change: "only black", "cheaper", "without Nike", "show more". To start over, click the
logo.

The page in this release is a working demo page (`frontend/index.html`). It does not yet show buttons for photo
search, "more like this", history or feedback; those work through the API below, and the designed interface that
uses them is Phase 10.

Limits that protect the app: messages are cut at 300 characters, one session can make 20 searches a minute and
500 a day, and photos are capped at 2 MB. All of them are in `config/settings.yaml` under `app`.

**Your data.** Conversations, preferences and feedback are stored in `data/app/cartly.db` on your computer and
nowhere else. Photos are resized in memory and never saved. `DELETE /history` clears everything.

### The API

The page talks to a local API at http://127.0.0.1:8000, which you can also call yourself:

| Route | What it does |
|---|---|
| `POST /turn` `{text, session_id?, more_like?}` | One conversation turn, streamed as server-sent events: `session`, `notice`, `status`, `filters`, `cards`, `note`, `suggestions`, `done`, `error`. `more_like` takes a product's ASIN |
| `POST /turn/image` (multipart `file`, `text?`, `session_id?`) | The same, searching with a photo (JPEG, PNG or WebP, up to 2 MB) |
| `GET /history`, `GET /history/{session_id}` | Past conversations, and one conversation's turns |
| `DELETE /history[?session_id=…]` | Clear one conversation, or all history and feedback |
| `POST /feedback` `{asin, value, session_id?}` | Thumbs up (`1`) or down (`-1`) on a product |
| `GET /preferences`, `PUT /preferences` | Stored preferences |

For example:

```bash
curl -N -X POST http://127.0.0.1:8000/turn -H "Content-Type: application/json" -d "{\"text\": \"red saree for wedding\"}"
```

The shape of every event is documented at the top of `backend/app/api/server.py`.

## Troubleshooting

| Problem | What to do |
|---|---|
| `setup.py` says Kaggle needs a token | Follow step 2 above, then run setup again |
| `Docker is not on PATH` or `docker compose failed` | Install Docker Desktop, start it, wait until it is running, and run the command again |
| Docker Desktop shows an error about `dockerInference` or `engine.sock` and quits | Quit Docker Desktop, run `wsl --shutdown` in a terminal, then start Docker Desktop again from the Start menu |
| doctor says Qdrant is not reachable | Docker is not running, or Qdrant did not start: `docker compose -f deploy/docker-compose.yml -p cartly up -d` |
| The page says "writer offline" | Qwen is not running. Start Cartly without `--no-qwen`, and check that `models/qwen/` has the GGUF (`setup.py --only qwen`) |
| Searches are slow | Close heavy programs, such as a browser with many tabs. Try the lite profile |
| `checksum mismatch` | The download was broken and has been removed. Run setup again |
| Anything else | Run `python scripts/doctor.py` and include its output when you ask for help |

## What is in this repository

| Folder | What is there |
|---|---|
| `backend/app/api/` | The local API (FastAPI): the turn stream, photo uploads, history, feedback; serves the page |
| `backend/app/understand/` | Step 1: the rule parser, the lexicon, Laya's one-pass heads, and the router that turns a message into a plan |
| `backend/app/retrieve/` | Steps 2 and 3: query encoders, Qdrant search and merging, the ranker, relaxation, the index builder |
| `backend/app/generate/` | Step 4: the facts sheet, the prompts, the llama-server client, the sentence checker |
| `backend/app/memory/` | Session state and the local SQLite store |
| `backend/tests/` | Unit and integration tests |
| `frontend/` | The demo page |
| `config/` | All settings: `settings.yaml` (paths, models, limits), `retrieval.yaml` (search and ranking weights), `category_profiles.yaml` (how each group behaves), lexicons, Laya calibration |
| `scripts/` | `setup.py`, `start.py`, `doctor.py`; the release scripts; the offline pipeline that built the catalog (`catalog/`, `generate/`, `kaggle/`, `onnx/`, `understand/`, `qwen/`) |
| `eval/` | The test sets and scripts: G1 hand-written queries, G2 known-item queries, G3 conversations, ablation and tuning |
| `release/` | What ships (`files.yaml`) and the checksums (`manifest.json`) |
| `deploy/` | The Docker Compose file for Qdrant |
| `phase4/`, `phase5/`, `phase6/` | Command-line tools and notes from building each phase (search CLI, router, writer) |
| `docs/` | The design documents, one per part ([index](docs/README.md)) |
| `progress.md` | Where every phase stands, with every measurement and decision |

Not in git, because they are downloaded or built: `data/` (catalog, vectors, local database), `models/`
(weights) and `tools/` (llama-server).

## For developers

```bash
pip install -r requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -X utf8 -m pytest -q backend/tests/test_rank.py backend/tests/test_api.py   # no Qdrant or models needed
python phase4/run.py test                                                         # everything; Qdrant running
```

- **Run the API alone:** `python -X utf8 -m uvicorn backend.app.api.server:app --host 127.0.0.1 --port 8000`.
- **Search from the command line:** `python phase4/run.py search "red saree under 2000"` (see
  [phase4/use.md](phase4/use.md)).
- **Profiles:** the `CARTLY_PROFILE` environment variable (`lite` or `full`) picks the catalog and the Qdrant
  collection.
- **Evaluate:** `eval/ablation_g1.py` (hand-written queries), `eval/ablation_g2_laya.py` (known-item queries),
  `eval/g3.py` (conversation scripts), `eval/tune_ranker.py` (ranker weights), `eval/g1_failures.py` (why results
  miss). Results go to `data/eval/` and to the `.md` files beside the scripts.
- **Rebuild the catalog from the source datasets:** the offline pipeline in `scripts/catalog/` and
  `scripts/kaggle/`, described in [docs/03](docs/03-offline-feature-pipeline.md). The heavy parts ran on free
  Kaggle GPUs. The raw source datasets (about 2.1 GB, not re-hosted) download into `data/raw/` with:

  ```bash
  kaggle datasets download lokeshparab/amazon-products-dataset -p data/raw/a_lokeshparab --unzip
  kaggle datasets download asaniczka/amazon-india-products-2023-1-5m-products -p data/raw/b_asaniczka --unzip
  hf download McAuley-Lab/Amazon-Reviews-2023 asin2category.json --repo-type dataset --local-dir data/raw/c_mcauley
  kaggle datasets download indrajeetbadhel/real-time-amazon-india-product-data -p data/raw/d_indrajeet --unzip
  ```

  [download.txt](download.txt) lists every downloadable file with its size and checksum. A rebuild will not be
  byte-identical: the LLM-written descriptions and tags change from run to run, which is why the built catalog is
  published as the reference copy.
- **Make a release:** `scripts/release_build.py` writes the licence-filtered catalog to `.release/`, and
  `scripts/release_manifest.py` hashes it and the model files into `release/manifest.json`.

## How well it works

Measured on the reference laptop. G1 is about 330 queries written by hand, each with what a right answer must
satisfy; it is never used for training. The full table and the method are in
[docs/09](docs/09-evaluation-and-phases.md).

| Configuration | nDCG@10 | Share of the top 10 meeting every hard constraint |
|---|---|---|
| Keyword search only | 0.505 | 0.498 |
| Text vectors only | 0.633 | 0.622 |
| Text + image + keyword, equal weights | 0.661 | 0.646 |
| + rule parser filters | 0.722 | 0.704 |
| + Laya plan | 0.805 | 0.786 |
| + ranker and variety (Cartly) | **0.810** | **0.789** |

Search takes about 20–30 ms on a quiet laptop, plus about 150 ms for Laya; the note streams in after the
products.

## Data, models and licences

- **Catalog:** built from two Kaggle datasets of Amazon India listings,
  [lokeshparab's](https://www.kaggle.com/datasets/lokeshparab/amazon-products-dataset) (CC BY-NC 4.0) and
  [asaniczka's](https://www.kaggle.com/datasets/asaniczka/amazon-india-products-2023-1-5m-products) (ODC-By), with
  descriptions and tags written by Cartly's offline pipeline. It is published as CC BY-NC 4.0: **non-commercial
  use only**, with attribution. Product images are not copied; products link to Amazon's images and pages.
- **Models:** Apache-2.0, as their bases (Laya-multilingual on mmBERT-base, Qwen3-Embedding-0.6B, SigLIP2). Qwen3
  and llama.cpp are downloaded from their own repositories.
- What each source allows and what the release leaves out: [docs/14](docs/14-licence-check.md).
- **Code:** licence to be chosen at release.

## Status and known limits

- **Books are almost absent from the released catalog.** Nearly all books came from a dataset with no stated
  licence, so they are left out of the public release (docs/14). The developer's local catalog has them.
- About 79% of the top-10 results meet every hard constraint of the query; the target is 85%. Stationery and
  books are the weakest groups.
- Only English and Hinglish are tested. Prices are in ₹ as listed when the source data was collected; they are
  not live.
- The page is a demo page. The designed interface, a demo recording and the full fresh-clone test are still to
  come; [progress.md](progress.md) lists every open item.
