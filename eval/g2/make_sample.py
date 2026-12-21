"""G2 step 1: pick the 2,000 hold-out products and write their facts in batches for the query writers.

Stratified by group (at least 40 per group, the rest by group share), seed 42. The hold-out ASINs are
written to data/eval/g2/holdout_asins.json; Phase 5 training data must leave them out.
Each product gets a query style so the set mixes short, descriptive, budget and use-case queries.

    python -I -X utf8 eval/g2/make_sample.py
"""

import json
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "eval" / "g2"
TOTAL, MIN_PER_GROUP, BATCHES = 2000, 40, 5
STYLES = [("short", 0.30), ("descriptive", 0.35), ("budget", 0.20), ("use_case", 0.15)]


def clean(v):
    if hasattr(v, "tolist"):
        v = v.tolist()
    if isinstance(v, float) and v != v:
        return None
    if isinstance(v, list):
        v = [x for x in v if x not in (None, "")]
        return v or None
    return v if v not in ("", "{}") else None


def main():
    cat = pd.read_parquet(ROOT / "data" / "catalog" / "catalog.parquet")
    rng = random.Random(42)
    shares = cat.category_l1.value_counts(normalize=True)
    want = {g: max(MIN_PER_GROUP, round(TOTAL * s)) for g, s in shares.items()}
    over = sum(want.values()) - TOTAL
    for g in shares.index:  # trim the overshoot from the largest groups
        if over <= 0:
            break
        cut = min(over, want[g] - MIN_PER_GROUP)
        want[g] -= cut
        over -= cut
    picks = []
    for g, n in want.items():
        rows = cat[cat.category_l1 == g]
        picks.extend(rows.sample(n=min(n, len(rows)), random_state=42).to_dict("records"))
    rng.shuffle(picks)

    keep = ["asin", "category_l1", "category_l2", "title", "brand", "author", "price_inr", "colors", "color_family",
            "pattern", "gender", "material", "best_for", "topics", "audience", "caption", "logo_brands", "diet"]
    items = []
    for r in picks:
        f = {k: clean(r.get(k)) for k in keep}
        f["description"] = (clean(r.get("description")) or "")[:300] or None
        attrs = json.loads(r["attrs"]) if isinstance(r.get("attrs"), str) else {}
        f["attrs"] = {k: v for k, v in attrs.items() if v not in (None, "", [])} or None
        style = rng.choices([s for s, _ in STYLES], [w for _, w in STYLES])[0]
        if style == "budget" and not f["price_inr"]:
            style = "descriptive"
        f["style"] = style
        items.append({k: v for k, v in f.items() if v is not None})

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "holdout_asins.json").write_text(json.dumps(sorted(i["asin"] for i in items)))
    for b in range(BATCHES):
        with open(OUT / f"facts_{b}.jsonl", "w", encoding="utf-8") as f:
            for it in items[b::BATCHES]:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(len(items), "products;", dict(sorted(want.items())))
    print(pd.Series([i["style"] for i in items]).value_counts().to_dict())


if __name__ == "__main__":
    main()
