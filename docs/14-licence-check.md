# 14 — Licence Check (Phase 9, step 9.1)

Checked on 2026-10-28, before anything goes public (the Licence gate in [09](09-evaluation-and-phases.md)). Sources: the Kaggle API dataset metadata and the Hugging Face API licence tags. Rule: every published file must be allowed by the licence of everything it was made from. Where it is not, the file is left out and `scripts/setup.py` rebuilds it from the original source on the user's machine.

## Sources

| Source | Used for | Licence | Publish? |
|---|---|---|---|
| A. Kaggle `lokeshparab/amazon-products-dataset` | 43,094 catalog rows alone, 26,071 shared with B or D | CC BY-NC 4.0 | Yes, non-commercial, with attribution. This sets the licence of the whole published catalog |
| B. Kaggle `asaniczka/amazon-india-products-2023-1-5m-products` | 26,161 rows alone, 26,116 shared | ODC-By | Yes, with attribution |
| C. Hugging Face `McAuley-Lab/Amazon-Reviews-2023` | 4,000 books: description text and `books_reviews.parquet` (review text) | No licence stated on the card; the authors only give a contact address | **No** for its text (descriptions, reviews). Your call, see below |
| D. Kaggle `indrajeetbadhel/real-time-amazon-india-product-data` | 622 rows alone, 123 shared | "other", no terms given; collected through a RapidAPI service | **No** for the 622 D-only rows. Shared rows keep A or B as their source |
| Amazon listings (via A, B, D) | Titles, prices, ratings, image URLs | Amazon's own content | Image files are never copied: only `m.media-amazon.com` URLs and our image vectors ship |

## Models

| Model | Shipped as | Licence | Publish? |
|---|---|---|---|
| Laya (`convaiinnovations/laya-multilingual`, mmBERT-base underneath) | Fine-tuned Laya heads, ONNX | Apache-2.0 (Laya), MIT (mmBERT-base) | Yes, with the licence and a NOTICE naming the base |
| `Qwen/Qwen3-Embedding-0.6B` | Text encoder ONNX, 8-bit | Apache-2.0 | Yes |
| `google/siglip2-base-patch16-224` | Text and image tower ONNX | Apache-2.0 | Yes |
| `Qwen/Qwen3-0.6B` GGUF (`unsloth/Qwen3-0.6B-GGUF`) | Not re-hosted; downloaded from upstream at a pinned revision | Apache-2.0 | Not needed |
| `llama-server` (`ggml-org/llama.cpp`) | Not re-hosted; downloaded from the release page at a pinned tag | MIT | Not needed |

## What this means for the release

- **Kaggle dataset licence: CC BY-NC 4.0**, the strictest of A and B. The dataset card names A and B and links them.
- **Generated text** (94,969 descriptions, captions, tags) was written by our offline pipeline from A and B listings, so it ships under the same CC BY-NC 4.0.
- **Left out of the Kaggle dataset:** the 622 D-only rows, and C's description and review text for the 4,000 books (`books_reviews.parquet`, those fields in `catalog.parquet` and `catalog.sqlite`).
- **Vectors:** text vectors are made from the published text, so the C-derived book vectors are left out too; image vectors are made from Amazon images (as in A and B) and ship.
- **Model repo licence: Apache-2.0**, with a NOTICE file.

## Decision (2026-10-28)

Your call: **option 3, drop the C books.** `scripts/release_build.py` writes the release copies without the 4,000 C-only books and the 622 D-only rows (full: 95,378 products, lite: 9,392). Nearly every book came from C, so the released catalog has 1 book left, the lexicon has no authors, and the books group effectively disappears for users of the release. The local development catalog (100,000 products) and the G1 numbers in docs/09 still include the C books. Options 1 and 2 below remain open if books should come back.

## Options that were considered

C's book text was the open question. Options:

1. **Leave it out and rebuild on setup** (recommended): `setup.py` downloads the 4,000 books from the public Hugging Face dataset and runs the books step of the pipeline (s27) locally. The text and vectors end up identical, and nothing is re-hosted.
2. **Ask the authors** (yphou at ucsd.edu) for permission to republish, and ship it as is if they agree.
3. **Drop the C books** and keep books from A and B only (books nDCG@10 would fall; G1 books group is already the second weakest).
