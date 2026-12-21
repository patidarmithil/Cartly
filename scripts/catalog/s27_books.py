"""Step 2.7, part 1b: turn the books pulled from dataset C into candidate rows shaped like the pool.

Takes 1.3 times the books target, split over subjects by BOOK_SUBJECTS, most-rated first. Books whose
titles start the same way ("Think and Grow Rich", "Think and Grow Rich: The Original...") count as one,
and so do two titles by one author where one begins with the other.
Books carry no ₹ price: `price_inr` is null and `price_source` is "none".

Usage: python s27_books.py <c_books dir> <interim dir>
"""
import sys, os, re, gzip, json
import pandas as pd
from category_map import TARGETS, book_quotas

OVERSAMPLE = 1.3
R_CUT = re.compile(r"[:;(\[!]| - | – ")
R_EDITION = re.compile(r"[;(].*$")

src, interim = sys.argv[1], sys.argv[2]
reviews = pd.read_json(os.path.join(src, "c_books_reviews.jsonl.gz"), lines=True, dtype={"parent_asin": str})
review_count = reviews.parent_asin.value_counts()


def text(value):
    """Join a list of paragraphs, dropping the section headings Amazon mixes in."""
    parts = value if isinstance(value, list) else [value] if value else []
    keep = [p.strip() for p in parts if isinstance(p, str) and len(p.strip()) > 40]
    return "\n".join(keep)[:4000]


rows, seen, by_author, quotas = [], set(), {}, book_quotas(round(TARGETS["books"] * OVERSAMPLE))
taken = dict.fromkeys(quotas, 0)
with gzip.open(os.path.join(src, "c_books_meta.jsonl.gz"), "rt", encoding="utf-8") as fh:  # most-rated first
    for line in fh:
        r = json.loads(line)
        subject = r["categories"][1]
        if subject not in quotas or taken[subject] >= quotas[subject]:
            continue
        words = re.findall(r"[a-z0-9]+", R_CUT.split(r["title"].lower())[0])
        key = "".join(w for w in words if w not in ("the", "a", "an"))
        mine = by_author.setdefault(re.sub(r"[^a-z]+", "", r["author"].lower()), [])
        if len(key) < 3 or key in seen or any(key.startswith(k) or k.startswith(key) for k in mine):
            continue
        seen.add(key)
        mine.append(key)
        taken[subject] += 1
        details = r["details"] or {}
        pages = next((v for k, v in details.items() if k in ("Paperback", "Hardcover", "Mass Market Paperback", "Board book")), None)
        rows.append({
            "asin": r["parent_asin"], "title": r["title"].strip(), "title_lang": "en", "title_truncated": False,
            "url": f"https://www.amazon.in/dp/{r['parent_asin']}", "image_url": r["image"], "has_image_url": True,
            "image_role": "minimal", "group": "books", "category_l2": subject,
            "source_category": " > ".join(r["categories"]),
            "brand_guess": R_EDITION.sub("", details.get("Publisher") or "").strip().lower(),
            "price_inr": None, "mrp_inr": None, "discount_pct": None, "price_source": "none",
            "rating": r["average_rating"], "rating_count": r["rating_number"], "bought_last_month": 0,
            "is_best_seller": False, "sources": "c", "variant_count": 1, "variant_asins": [],
            "picked_as": "popular", "author": r["author"], "book_format": r["subtitle"], "book_pages": pages,
            "description": text(r["description"]), "features": text(r["features"]),
            "reviews_pulled": int(review_count.get(r["parent_asin"], 0)),
        })
out = pd.DataFrame(rows)
out.to_parquet(os.path.join(interim, "candidates_books.parquet"), index=False)
reviews[reviews.parent_asin.isin(set(out.asin))].to_parquet(os.path.join(interim, "books_reviews.parquet"), index=False)
print("book candidates", len(out), "| with description", int((out.description != "").sum()),
      "| with reviews", int((out.reviews_pulled > 0).sum()), "| median reviews", out.reviews_pulled.median())
print({s: f"{taken[s]}/{quotas[s]}" for s in quotas if taken[s] < quotas[s]})
print(out.sample(12, random_state=2)[["category_l2", "title", "author", "rating_count", "reviews_pulled"]].to_string(max_colwidth=50))
