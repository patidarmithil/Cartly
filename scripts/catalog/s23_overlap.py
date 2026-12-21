"""Step 2.3: ASIN overlap of datasets A and B with the Amazon Reviews 2023 index.

Streams asin2category.json (1.2 GB, one JSON object) instead of loading it, and keeps
only the ASINs that also appear in A or B.

Usage: python -I -X utf8 s23_overlap.py <data/raw dir> <data/interim dir>
Writes c_matched.tsv (asin, c_category, in_a, in_b) and overlap.json.
"""
import sys, csv, re, json, os, collections

csv.field_size_limit(10**9)
raw, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
ASIN = re.compile(r"/dp/([A-Z0-9]{10})(?:[/?]|$)")
DEVA = re.compile(r"[ऀ-ॿ]")
PAIR = re.compile(r'"([^"]+)":\s*"([^"]*)"')

a = {}  # asin -> main_category (a non-"stores" label wins)
with open(os.path.join(raw, "a_lokeshparab", "Amazon-Products.csv"), encoding="utf-8-sig", errors="replace", newline="") as fh:
    for r in csv.DictReader(fh):
        m = ASIN.search(r["link"] or "")
        if m and (m.group(1) not in a or a[m.group(1)] == "stores"):
            a[m.group(1)] = r["main_category"]

b = {}  # asin -> (categoryName, title is English)
with open(os.path.join(raw, "b_asaniczka", "amz_in_total_products_data_processed.csv"), encoding="utf-8-sig", errors="replace", newline="") as fh:
    for r in csv.DictReader(fh):
        b[r["asin"].strip()] = (r["categoryName"], not DEVA.search(r["title"] or ""))

c_total = 0
c_cats = collections.Counter()
hit_cat = collections.Counter()
a_hit = collections.Counter()
b_hit = collections.Counter()
b_hit_en = 0
n_a = n_b = 0
with open(os.path.join(raw, "c_mcauley", "asin2category.json"), encoding="utf-8") as fh, \
        open(os.path.join(out, "c_matched.tsv"), "w", encoding="utf-8", newline="") as w:
    w.write("asin\tc_category\tin_a\tin_b\n")
    tail = ""
    while True:
        chunk = fh.read(32 * 1024 * 1024)
        if not chunk:
            break
        buf = tail + chunk
        end = 0
        for m in PAIR.finditer(buf):
            end = m.end()
            k, v = m.group(1), m.group(2)
            c_total += 1
            c_cats[v] += 1
            ia, ib = k in a, k in b
            if ia or ib:
                w.write(f"{k}\t{v}\t{int(ia)}\t{int(ib)}\n")
                hit_cat[v] += 1
                if ia:
                    n_a += 1
                    a_hit[a[k]] += 1
                if ib:
                    n_b += 1
                    b_hit[b[k][0]] += 1
                    b_hit_en += b[k][1]
        tail = buf[end:]

a_tot = collections.Counter(a.values())
b_tot = collections.Counter(v[0] for v in b.values())
b_en = sum(v[1] for v in b.values())
pct = lambda n, d: round(100 * n / d, 2) if d else 0.0
res = {
    "c_index_entries": c_total,
    "c_categories": dict(c_cats.most_common()),
    "a_unique": len(a), "a_matched": n_a, "a_matched_pct": pct(n_a, len(a)),
    "b_unique": len(b), "b_matched": n_b, "b_matched_pct": pct(n_b, len(b)),
    "b_english_title": b_en, "b_english_matched": b_hit_en, "b_english_matched_pct": pct(b_hit_en, b_en),
    "matched_by_c_category": dict(hit_cat.most_common()),
    "a_by_main_category": {k: [a_hit[k], v, pct(a_hit[k], v)] for k, v in a_tot.most_common()},
    "b_top_categories": {k: [b_hit[k], v, pct(b_hit[k], v)] for k, v in b_tot.most_common(60)},
}
with open(os.path.join(out, "overlap.json"), "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=1)
res.pop("b_top_categories")
print(json.dumps(res, ensure_ascii=False, indent=1))
