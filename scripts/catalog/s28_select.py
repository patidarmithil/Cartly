"""Step 2.8: fill the group targets, write catalog_base.parquet and the data report.

Reads the candidates and the image status files from step 2.7. A product whose image failed keeps
its place only when the group needs it: products with an image are chosen first, and in `visual`
groups at most 5% of the target may be image-less.

Usage: python s28_select.py <interim dir> <catalog dir> <report.md>
"""
import sys, os, json, datetime
import pandas as pd
from category_map import GROUPS, TARGETS, book_quotas
from selection import pick

NAMES = {
    "womens_clothing": "Women's clothing", "mens_clothing": "Men's clothing", "footwear": "Footwear",
    "bags_watches_accessories": "Bags, watches, accessories", "jewellery": "Jewellery",
    "mobiles": "Mobiles and accessories", "laptops_computers": "Laptops and computers", "audio": "Audio",
    "tv_cameras_wearables": "TVs, cameras, wearables", "home_kitchen": "Home and kitchen",
    "beauty": "Beauty and personal care", "sports": "Sports and fitness", "toys_baby": "Toys and baby",
    "car_bike": "Car and bike accessories", "stationery": "Stationery and office", "books": "Books",
    "grocery": "Grocery and gourmet", "digital": "Digital goods",
}
COLUMNS = ["asin", "title", "title_truncated", "url", "image_url", "image_file", "has_image", "image_role",
           "category_l1", "category_l2", "source_category", "brand_guess", "author", "price_inr", "mrp_inr",
           "discount_pct", "price_source", "rating", "rating_count", "bought_last_month", "is_best_seller",
           "description", "features", "text_source", "book_format", "book_pages", "reviews_pulled",
           "variant_count", "variant_asins", "sources", "picked_as"]

interim, catalog_dir, report_path = sys.argv[1:4]
os.makedirs(catalog_dir, exist_ok=True)

cand = pd.concat([pd.read_parquet(os.path.join(interim, "candidates.parquet")),
                  pd.read_parquet(os.path.join(interim, "candidates_books.parquet"))], ignore_index=True)
status = pd.concat([pd.read_csv(os.path.join(interim, f), sep="\t", names=["asin", "status", "bytes"], dtype=str)
                    for f in ("image_status.tsv", "image_status_books.tsv")]).drop_duplicates("asin", keep="last")
cand = cand.merge(status[["asin", "status"]], on="asin", how="left")
missing = int(cand.status.isna().sum())
if missing:
    sys.exit(f"{missing} candidates have no image status yet; finish s27_images.py first")
cand["has_image"] = cand.status == "ok"

parts, per_group = [], {}
for group, target in TARGETS.items():
    rows = cand[cand.group == group]
    with_image, without = rows[rows.has_image], rows[~rows.has_image]
    if group == "books":
        order = with_image.assign(has_text=with_image.description != "").sort_values(
            ["has_text", "rating_count"], ascending=False)
        chosen = pd.concat([order[order.category_l2 == s].head(q) for s, q in book_quotas(target).items()])
        rest = order[~order.asin.isin(chosen.asin)]
        part = pd.concat([chosen, rest.head(target - len(chosen))]).drop(columns="has_text")
    else:
        part, _ = pick(with_image, target)
    short = target - len(part)
    if short > 0 and len(without):
        allowed = min(short, int(0.05 * target)) if GROUPS[group] == "visual" else short
        part = pd.concat([part, without.sort_values("rating_count", ascending=False).head(allowed)])
    parts.append(part)
    priced = part.price_inr.notna()
    per_group[group] = {
        "target": target, "candidates": len(rows), "candidates_image_dead": len(without), "selected": len(part),
        "with_image": int(part.has_image.sum()), "with_inr_price": int(priced.sum()),
        "with_10_ratings": int((part.rating_count >= 10).sum()), "no_ratings": int((part.rating_count == 0).sum()),
        "median_price_inr": None if not priced.any() else float(part.price_inr[priced].median()),
        "truncated_titles": int(part.title_truncated.sum()),
        "sub_categories": part.category_l2.value_counts().head(8).to_dict(),
    }

out = pd.concat(parts, ignore_index=True)
assert out.asin.is_unique
out = out.rename(columns={"group": "category_l1"})
out["image_file"] = [f"{a[-2:]}/{a}.jpg" if ok else None for a, ok in zip(out.asin, out.has_image)]
out["variant_asins"] = [[] if v is None else list(v) for v in out.variant_asins]
out["text_source"] =out.category_l1.map(lambda g: "amazon_reviews_2023" if g == "books" else None)
out = out[COLUMNS]
out.to_parquet(os.path.join(catalog_dir, "catalog_base.parquet"), index=False)
reviews = pd.read_parquet(os.path.join(interim, "books_reviews.parquet"))
reviews = reviews[reviews.parent_asin.isin(set(out.asin))]
reviews.to_parquet(os.path.join(catalog_dir, "books_reviews.parquet"), index=False)

clean = json.load(open(os.path.join(interim, "clean_report.json"), encoding="utf-8"))
overlap = json.load(open(os.path.join(interim, "overlap.json"), encoding="utf-8"))
books = out[out.category_l1 == "books"]
summary = {
    "rows": len(out), "with_image": int(out.has_image.sum()), "with_inr_price": int(out.price_inr.notna().sum()),
    "with_rating_count": int((out.rating_count > 0).sum()), "by_source": out.sources.value_counts().to_dict(),
    "image_status": status[status.asin.isin(set(cand.asin))].status.value_counts().to_dict(),
    "books_with_description": int((books.description != "").sum()),
    "books_with_reviews": int((books.reviews_pulled > 0).sum()), "book_reviews": len(reviews),
    "per_group": per_group,
}
with open(os.path.join(catalog_dir, "catalog_base_report.json"), "w", encoding="utf-8") as fh:
    json.dump(summary, fh, indent=1, ensure_ascii=False)


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "—"


def num(n):
    return f"{n:,}"


n = len(out)
drops = clean["drops"]
md = [
    "# 13 — Data report",
    "",
    f"Written by `scripts/catalog/s28_select.py` on {datetime.date.today().isoformat()}. Every number here is counted "
    "from `data/catalog/catalog_base.parquet` or from the step reports beside it. Nothing is estimated.",
    "",
    "## The catalog",
    "",
    "| Measure | Value |",
    "|---------|-------|",
    f"| Products | {num(n)} |",
    f"| With a working image | {num(summary['with_image'])} ({pct(summary['with_image'], n)}) |",
    f"| With a ₹ price | {num(summary['with_inr_price'])} ({pct(summary['with_inr_price'], n)}) |",
    f"| With at least one rating | {num(summary['with_rating_count'])} ({pct(summary['with_rating_count'], n)}) |",
    f"| Titles cut off with `...` in the source | {num(int(out.title_truncated.sum()))} ({pct(int(out.title_truncated.sum()), n)}) |",
    f"| With a description from the source | {num(summary['books_with_description'])} (books only) |",
    f"| With review text | {num(summary['books_with_reviews'])} books, {num(summary['book_reviews'])} reviews |",
    "",
    "Where the rows come from (`a` = lokeshparab, `b` = asaniczka, `d` = indrajeetbadhel, `c` = Amazon Reviews 2023):",
    "",
    "| Source | Products |",
    "|--------|----------|",
    *[f"| `{s}` | {num(c)} |" for s, c in summary["by_source"].items()],
    "",
    "## Counts per group",
    "",
    "| Group | Image role | Target | Selected | With image | With ₹ price | 10+ ratings | No ratings | Median price |",
    "|-------|-----------|--------|----------|------------|--------------|-------------|------------|--------------|",
    *[f"| {NAMES[g]} | {GROUPS[g]} | {num(v['target'])} | {num(v['selected'])} | {pct(v['with_image'], v['selected'])} | "
      f"{pct(v['with_inr_price'], v['selected'])} | {pct(v['with_10_ratings'], v['selected'])} | "
      f"{pct(v['no_ratings'], v['selected'])} | {'—' if v['median_price_inr'] is None else '₹' + num(round(v['median_price_inr']))} |"
      for g, v in per_group.items()],
    "",
    "Largest sub-categories in each group:",
    "",
    "| Group | Sub-categories (products) |",
    "|-------|---------------------------|",
    *[f"| {NAMES[g]} | {', '.join(f'{k} ({num(c)})' for k, c in list(v['sub_categories'].items())[:6])} |"
      for g, v in per_group.items()],
    "",
    "## Images",
    "",
    f"One 384 px image was requested for each of the {num(len(cand))} candidates.",
    "",
    "| Result | Candidates |",
    "|--------|------------|",
    *[f"| `{s}` | {num(c)} |" for s, c in summary["image_status"].items()],
    "",
    "Files are in `data/images/384/<last two characters of the ASIN>/<asin>.jpg`; the path is in `image_file`.",
    "",
    "## Match with Amazon Reviews 2023",
    "",
    f"{overlap['a_matched_pct']}% of dataset A's ASINs and {overlap['b_matched_pct']}% of dataset B's are in the review "
    "dataset, checked against its full index. The join was dropped. Books are taken from that dataset directly and are "
    "the only products with a source description and review text.",
    "",
    "## What was dropped",
    "",
    f"Starting point: {num(clean['merged_unique_asins'])} products after merging A, B and D by ASIN.",
    "",
    "| Reason | Products |",
    "|--------|----------|",
    f"| Repeated ASIN inside dataset A | {num(drops['a_repeat_asin'])} |",
    f"| Outside the 18 groups | {num(drops['outside_18_groups'])} |",
    f"| No ₹ price | {num(drops['no_price'])} |",
    f"| Title under three words | {num(drops['title_under_3_words'])} |",
    f"| Colour or size variant of a kept product | {num(drops['variant_of_another_row'])} |",
    f"| Title in Hindi script, or mixed | {num(clean['pool_by_lang']['hi'] + clean['pool_by_lang']['mixed'])} |",
    f"| English-titled, but not chosen for a place | {num(clean['pool_by_lang']['en'] - int((out.category_l1 != 'books').sum()))} |",
    "",
    "## Known limits",
    "",
    "- Prices and ratings are from 2023, except the few hundred rows that dataset D refreshed.",
    "- Books have no ₹ price. They are hidden whenever the user gives a budget.",
    "- Real smartphones and laptops are few, because most of them carry Hindi titles in the source. "
    "The mobiles and laptops groups are mostly accessories and components.",
    "- Stationery holds only the English-titled rows that exist.",
    "- Sub-category names come from two sources and overlap (for example `Clothing` and `Western Wear`). "
    "Phase 3 rule attributes give each product a product type.",
    "- Book subjects come from Amazon's shelving and are sometimes wrong. Phase 3 tags topics from the text.",
    "- The mapping of source categories to groups was checked on samples, not row by row.",
    "",
]
with open(report_path, "w", encoding="utf-8") as fh:
    fh.write("\n".join(md))
print(json.dumps({k: v for k, v in summary.items() if k != "per_group"}, indent=1))
print({g: (v["selected"], v["target"]) for g, v in per_group.items() if v["selected"] != v["target"]})
