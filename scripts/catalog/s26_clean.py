"""Step 2.6: clean A, B and D, merge by ASIN, map to the 18 groups, collapse variants.

Usage: python -I -X utf8 s26_clean.py <data/raw dir> <data/interim dir>
Writes pool.parquet, category_map_b.tsv, clean_report.json and map_samples.txt.

The pool keeps every usable product, including Hindi-titled ones (flagged in title_lang),
so that step 2.8 can choose what fills each quota.
"""
import sys, csv, re, json, os, html, random, collections

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from category_map import GROUPS, A_MAIN, A_SUB, D_MAP, B_ROWS

import pandas as pd

csv.field_size_limit(10**9)
raw, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
random.seed(7)

ASIN = re.compile(r"/dp/([A-Z0-9]{10})(?:[/?]|$)")
ASIN_OK = re.compile(r"^[A-Z0-9]{10}$")
DEVA = re.compile(r"[ऀ-ॿ]")
LATIN = re.compile(r"[A-Za-z]")
WS = re.compile(r"\s+")
IMG_DEAD = re.compile(r"/images/W/[^/]+/images/I/")
BRACKETS = re.compile(r"\([^)]*\)|\[[^\]]*\]")
NON_ALNUM = re.compile(r"[^0-9a-zऀ-ॿ]+")
GENERIC_FIRST = {"men's", "mens", "men", "women's", "womens", "women", "unisex", "boys", "boy's", "girls", "girl's",
                 "kids", "kid's", "adult", "analog", "digital", "generic", "the", "a", "new", "for", "pack", "set",
                 "combo", "premium", "original", "(renewed)", "(refurbished)", "unisex-adult", "unisex-child", "baby"}

# ---------- title rules ----------
R_GIFT = re.compile(r"\b(e-?gift ?card|gift ?card|gift voucher)\b", re.I)
R_NOT_GIFT = re.compile(r"rakhi|राखी|\b(box|holder|envelope|sleeve|greeting|printer|pvc)\b", re.I)
R_PHONE =re.compile(r"\b\d{1,2} ?GB RAM\b.*\b\d{2,4} ?GB (Storage|ROM)\b|\(\s*[^)]*,\s*\d{1,2} ?GB(?: RAM)?[,+ ]+\d{2,4} ?GB[^)]*\)", re.I)
R_NOT_PHONE = re.compile(r"\b(laptop|notebook|tablet|tab|ipad|desktop|case|cover|protector|tempered|tv|box|mini pc|pc|panel|projector|"
                         r"player|smart ?watch|stick|dongle|car stereo|android \d+)\b|लैपटॉप|टैबलेट|डेस्कटॉप|बॉक्स|पैनल|प्रोजेक्टर|टीवी", re.I)
R_JUNK = re.compile(r"^PTNR01A998WXY\b|\bOnline Practice Learning Course\b", re.I)
R_LAPTOP = re.compile(r"\b(laptop|macbook|chromebook|notebook)\b|लैपटॉप", re.I)
R_LAPTOP_SPEC = re.compile(r"\b(core i\d|i[3579]-\d{4,5}|ryzen|celeron|athlon|pentium|apple m[1-4]|m[1-4] chip|snapdragon x|mediatek)\b", re.I)
R_LAPTOP_ACC = re.compile(r"\b(bag|sleeve|stand|charger|adapter|adaptor|skin|cover|battery|protector|backpack|table|cooling|cooler|"
                          r"case|sticker|hinge|keyboard for|screen for|fan for|compatible|replacement|lock|riser|briefcase|messenger)\b|"
                          r"बैग|स्टैंड|चार्जर|कवर|बैटरी|बैकपैक|टेबल|केस|स्लीव", re.I)
R_SHOE = re.compile(r"\b(shoes?|sneakers?|sandals?|slippers?|flip.?flops?|loafers?|boots?|heels|clogs?|slides?|floaters?|crocs)\b|जूते|सैंडल|शूज़|स्लिपर", re.I)
R_JEWEL = re.compile(r"\b(necklace|earrings?|bracelet|pendant|jewell?ery|bangles?|mangalsutra|anklet|nose ?pin|kada)\b|हार|झुमके|कंगन", re.I)
R_ACC = re.compile(r"\b(watch|watches|sunglasses|belt|cap|hat|wallet|handbag|backpack|bag|clutch|duffle|purse|tie|scarf|stole|socks)\b|घड़ी|बैग|बेल्ट|बटुआ", re.I)
R_WOMEN = re.compile(r"\b(women'?s?|woman|girls?|ladies|lady|saree|kurti|lehenga)\b|महिला|लड़कियों|साड़ी", re.I)
R_AUDIO = re.compile(r"\b(headphones?|earbuds?|earphones?|neckband|speakers?|soundbar|headset|tws|home theat(er|re))\b|हेडफ़ोन|ईयरबड|स्पीकर", re.I)
R_TVCAM = re.compile(r"\b(smart ?watch|fitness band|television|tv|camera|tripod|projector|dslr|gimbal|ring light|playstation|ps5|xbox)\b|कैमरा|स्मार्टवॉच|टीवी", re.I)
R_MOBACC = re.compile(r"\b(tempered|screen (guard|protector)|back cover|mobile (holder|stand|cover)|power ?bank|charger|charging cable|"
                      r"usb cable|type-?c cable|selfie|sim card|otg|car mount|pop ?socket)\b|पावर बैंक|चार्जर", re.I)
# A's "Home Entertainment Systems" and B's hi-fi speaker category hold TV sets and TV remotes, covers and mounts.
R_TV = re.compile(r"\b(tv|television)\b|टीवी", re.I)
R_TV_SET = re.compile(r"\b\d{2,3} ?cm\b.*\b\d{2,3}(\.\d)? ?(inch|inches|\")|\b(hd ready|full hd|4k|ultra hd|uhd|qled|oled)\b", re.I)
R_TV_ACC = re.compile(r"\b(remote|cover|stand|mount|bracket|holder|shelf|trolley|set top box|stb|dth|cable|extender|blaster|"
                      r"screen guard|protector|fire tv stick|tv stick|tv box|dust)\b", re.I)
R_SOUND = re.compile(r"\b(headphones?|earbuds?|earphones?|neckband|speakers?|soundbar|sound bar|headset|subwoofer|tws|"
                     r"home theat(er|re)|amplifier|woofer)\b|हेडफ़ोन|ईयरबड|स्पीकर", re.I)
R_COMP = re.compile(r"\b(laptop|keyboard|mouse|pen ?drive|ssd|hdd|hard (disk|drive)|router|monitor|printer|usb hub|webcam|memory card|"
                    r"sd card|ink|toner|motherboard|graphics card|ram|desktop|wi-?fi|ethernet|hdmi|tablet|ipad|pc)\b|लैपटॉप|कीबोर्ड|माउस|मॉनिटर", re.I)


def fashion(default):
    def f(t):
        if R_SHOE.search(t):
            return "footwear"
        if R_JEWEL.search(t):
            return "jewellery"
        if R_ACC.search(t):
            return "bags_watches_accessories"
        if default == "gender":
            return "womens_clothing" if R_WOMEN.search(t) else "mens_clothing"
        return default
    return f


def electronics(t):
    if R_AUDIO.search(t):
        return "audio"
    if R_MOBACC.search(t):
        return "mobiles"
    if R_TVCAM.search(t):
        return "tv_cameras_wearables"
    if R_COMP.search(t):
        return "laptops_computers"
    return "other"


RESOLVERS = {
    "?fashion_any": fashion("other"),
    "?fashion_men": fashion("mens_clothing"),
    "?fashion_women": fashion("womens_clothing"),
    "?fashion_sport": fashion("sports"),
    "?fashion_kids": fashion("other"),
    "?clothing_by_gender": lambda t: "womens_clothing" if R_WOMEN.search(t) else "mens_clothing",
    "?electronics": electronics,
}
ELECTRONIC_GROUPS = {"mobiles", "laptops_computers", "audio", "tv_cameras_wearables", "other"}


def place(target, l2, title):
    """Return (group, category_l2) for one product."""
    if R_JUNK.search(title):
        return "other", l2
    group = RESOLVERS[target](title) if target.startswith("?") else target
    if R_GIFT.search(title) and not R_NOT_GIFT.search(title):
        return "digital", "Gift Cards"
    if group in ELECTRONIC_GROUPS:
        if R_PHONE.search(title) and not R_NOT_PHONE.search(title):
            return "mobiles", "Smartphones"
        if R_LAPTOP.search(title) and R_LAPTOP_SPEC.search(title) and not R_LAPTOP_ACC.search(title):
            return "laptops_computers", "Laptops"
        if group in ("audio", "tv_cameras_wearables") and R_TV.search(title) and not R_SOUND.search(title):
            if R_TV_ACC.search(title):
                return "tv_cameras_wearables", "TV Accessories"
            if R_TV_SET.search(title):
                return "tv_cameras_wearables", "Televisions"
    return group, l2


def num(s):
    try:
        v = float((s or "").replace("₹", "").replace(",", "").strip())
        return v if v > 0 else None
    except ValueError:
        return None


def clean_title(s):
    t = WS.sub(" ", html.unescape(html.unescape(s or ""))).strip()
    cut = t.endswith("...") or t.endswith("…")
    return t.rstrip(".… ").strip() if cut else t, cut


def lang(t):
    d, l = len(DEVA.findall(t)), len(LATIN.findall(t))
    if d == 0:
        return "en"
    return "mixed" if d < l else "hi"


def image(u):
    u = (u or "").strip()
    return IMG_DEAD.sub("/images/I/", u) if u.startswith("http") else None


drops = collections.Counter()
rows = {}  # asin -> dict
F = ("title", "title_lang", "title_truncated", "image_url", "group", "category_l2", "source_category",
     "price_inr", "mrp_inr", "rating", "rating_count", "sources", "bought_last_month", "is_best_seller")

# ---------- A ----------
with open(os.path.join(raw, "a_lokeshparab", "Amazon-Products.csv"), encoding="utf-8-sig", errors="replace", newline="") as fh:
    for r in csv.DictReader(fh):
        m = ASIN.search(r["link"] or "")
        if not m:
            drops["a_no_asin"] += 1
            continue
        asin = m.group(1)
        main, sub = r["main_category"], r["sub_category"]
        old = rows.get(asin)
        if old and not (old["source_category"].startswith("stores") and main != "stores"):
            drops["a_repeat_asin"] += 1
            continue
        title, cut = clean_title(r["name"])
        target = A_SUB.get((main, sub), A_MAIN.get(main, "other"))
        group, l2 = place(target, sub, title)
        dp, ap = num(r["discount_price"]), num(r["actual_price"])
        rt = num(r["ratings"])
        rows[asin] = dict(title=title, title_lang=lang(title), title_truncated=cut, image_url=image(r["image"]), group=group,
                          category_l2=l2, source_category=f"{main} > {sub}", price_inr=dp or ap, mrp_inr=ap,
                          rating=rt if rt and rt <= 5 else None, rating_count=num(r["no_of_ratings"]), sources="a",
                          bought_last_month=None, is_best_seller=False)

# ---------- B ----------
b_path = os.path.join(raw, "b_asaniczka", "amz_in_total_products_data_processed.csv")
counts = collections.Counter()
with open(b_path, encoding="utf-8-sig", errors="replace", newline="") as fh:
    for r in csv.DictReader(fh):
        counts[r["categoryName"] or ""] += 1
ordered = counts.most_common()
assert len(ordered) == len(B_ROWS), (len(ordered), len(B_ROWS))
b_map = {}
with open(os.path.join(out, "category_map_b.tsv"), "w", encoding="utf-8") as fh:
    fh.write("source_category\trows\ttarget\tenglish_name\n")
    for (name, n), (n_expected, target, english) in zip(ordered, B_ROWS):
        assert n == int(n_expected), (name, n, n_expected)
        assert target in GROUPS or target in RESOLVERS or target == "other", target
        b_map[name] = (target, english)
        fh.write(f"{name}\t{n}\t{target}\t{english}\n")

with open(b_path, encoding="utf-8-sig", errors="replace", newline="") as fh:
    for r in csv.DictReader(fh):
        asin = (r["asin"] or "").strip()
        if not ASIN_OK.match(asin):
            drops["b_no_asin"] += 1
            continue
        title, cut = clean_title(r["title"])
        p, lp = num(r["price"]), num(r["listPrice"])
        st, rv, bm = num(r["stars"]), num(r["reviews"]), num(r["boughtInLastMonth"])
        best = (r["isBestSeller"] or "").strip().lower() == "true"
        old = rows.get(asin)
        if old:
            # A's English title and category win; B fills gaps and replaces a cut-off title.
            if old["title_truncated"] and lang(title) == "en" and len(title) > len(old["title"]):
                old["title"], old["title_truncated"] = title, cut
            old["price_inr"] = old["price_inr"] or p
            old["mrp_inr"] = old["mrp_inr"] or lp
            old["rating"] = old["rating"] or (st if st and st <= 5 else None)
            old["rating_count"] = old["rating_count"] or rv
            old["image_url"] = old["image_url"] or image(r["imgUrl"])
            old["bought_last_month"], old["is_best_seller"] = bm, best
            old["sources"] = "a+b"
            continue
        target, english = b_map[r["categoryName"] or ""]
        group, l2 = place(target, english, title)
        rows[asin] = dict(title=title, title_lang=lang(title), title_truncated=cut, image_url=image(r["imgUrl"]), group=group,
                          category_l2=l2, source_category=r["categoryName"], price_inr=p, mrp_inr=lp,
                          rating=st if st and st <= 5 else None, rating_count=rv, sources="b",
                          bought_last_month=bm, is_best_seller=best)

# ---------- D (2026 scrape: its price and rating replace older values) ----------
with open(os.path.join(raw, "d_indrajeet", "amazon_products (1).csv"), encoding="utf-8-sig", errors="replace", newline="") as fh:
    for r in csv.DictReader(fh):
        asin = (r["asin"] or "").strip()
        if not ASIN_OK.match(asin):
            drops["d_no_asin"] += 1
            continue
        title, cut = clean_title(r["product_title"])
        group, l2 = D_MAP.get(r["search_category"], ("other", r["search_category"]))
        group, l2 = place(group, l2, title)
        st = num(r["product_star_rating"])
        old = rows.get(asin)
        rows[asin] = dict(title=title, title_lang=lang(title), title_truncated=cut, image_url=image(r["product_photo"]),
                          group=group, category_l2=l2, source_category=r["search_category"],
                          price_inr=num(r["product_price"]), mrp_inr=num(r["product_original_price"]),
                          rating=st if st and st <= 5 else None, rating_count=num(r["product_num_ratings"]),
                          sources=(old["sources"] if old["sources"].endswith("d") else old["sources"] + "+d") if old else "d", bought_last_month=None,
                          is_best_seller=(r["is_best_seller"] or "").strip().lower() == "true")

merged = len(rows)
src_all = collections.Counter(v["sources"] for v in rows.values())

# ---------- drop unusable ----------
keep = {}
other_cats = collections.Counter()
for asin, v in rows.items():
    if v["group"] == "other":
        drops["outside_18_groups"] += 1
        other_cats[v["source_category"]] += 1
    elif len(v["title"].split()) < 3:
        drops["title_under_3_words"] += 1
    elif v["price_inr"] is None and GROUPS[v["group"]] != "minimal":
        drops["no_price"] += 1
    else:
        keep[asin] = v
del rows

df = pd.DataFrame.from_dict(keep, orient="index", columns=list(F))
del keep
df.index.name = "asin"
df = df.reset_index()
df["rating_count"] = df["rating_count"].fillna(0).astype("int64")
df["bought_last_month"] = df["bought_last_month"].fillna(0).astype("int64")
df.loc[df["mrp_inr"].notna() & (df["mrp_inr"] <= df["price_inr"]), "mrp_inr"] = None
df["discount_pct"] = ((1 - df["price_inr"] / df["mrp_inr"]) * 100).round(1)
df["price_source"] = df["price_inr"].notna().map({True: "listed_inr", False: "none"})
df["url"] = "https://www.amazon.in/dp/" + df["asin"]
df["has_image_url"] = df["image_url"].notna()
df["image_role"] = df["group"].map(GROUPS)


def brand(t):
    w = t.split()[0].strip(",:|-").lower() if t else ""
    return None if (not w or w in GENERIC_FIRST or DEVA.search(w) or w[0].isdigit()) else w


df["brand_guess"] = df["title"].map(brand)

# ---------- collapse variants: same group, same title once bracketed colour/size text is removed ----------
df["_key"] = df["group"] + "|" + df["title"].map(lambda t: NON_ALNUM.sub("", BRACKETS.sub(" ", t).lower()))
df = df.sort_values(["rating_count", "has_image_url", "asin"], ascending=[False, False, True], kind="stable")
grp = df.groupby("_key", sort=False)
df["variant_count"] = grp["asin"].transform("size").astype("int32")
variants = grp["asin"].agg(lambda s: ",".join(s.iloc[1:21]))
before = len(df)
df = df.drop_duplicates("_key", keep="first").copy()
df["variant_asins"] = df["_key"].map(variants)
drops["variant_of_another_row"] = before - len(df)

# ---------- collapse template listings: "Wireless Bluetooth Speaker For <model> Ultra Boost Bass ..." repeated per model ----------
# Rows of one group that start with the same four words and share a run of eight words later on are joined;
# clusters of five or more keep only their most-rated row.
def template_clusters(frame):
    words = frame["title"].str.lower().str.split()
    parent = {}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for _, idx in frame.groupby(frame["group"] + "|" + words.str[:4].str.join(" ")).groups.items():
        if len(idx) < 5:
            continue
        seen = {}
        for i in idx:
            parent.setdefault(i, i)
            w = words[i][4:-1]  # the last word may be cut mid-word
            for k in range(len(w) - 7):
                g = " ".join(w[k:k + 8])
                if g in seen:
                    a, b = find(i), find(seen[g])
                    if a != b:
                        parent[a] = b
                else:
                    seen[g] = i
    roots = collections.defaultdict(list)
    for i in parent:
        roots[find(i)].append(i)
    return [c for c in roots.values() if len(c) >= 5]


before = len(df)
template_drop, template_groups = [], collections.Counter()
for c in template_clusters(df):
    c = sorted(c, key=lambda i: (-df.at[i, "rating_count"], df.at[i, "asin"]))
    df.at[c[0], "variant_count"] = int(df.loc[c, "variant_count"].sum())
    df.at[c[0], "variant_asins"] = ",".join(df.loc[c[1:21], "asin"])
    template_drop += c[1:]
    template_groups[df.at[c[0], "group"]] += len(c) - 1
df = df.drop(index=template_drop)
drops["template_listing"] = before - len(df)
df = df.drop(columns="_key").sort_values(["group", "rating_count"], ascending=[True, False]).reset_index(drop=True)

cols = ["asin", "title", "title_lang", "title_truncated", "url", "image_url", "has_image_url", "image_role", "group",
        "category_l2", "source_category", "brand_guess", "price_inr", "mrp_inr", "discount_pct", "price_source",
        "rating", "rating_count", "bought_last_month", "is_best_seller", "sources", "variant_count", "variant_asins"]
df[cols].to_parquet(os.path.join(out, "pool.parquet"), index=False)

# ---------- report ----------
rated = df["rating_count"] > 0
en = df["title_lang"] == "en"
tab = pd.DataFrame({
    "pool": df.groupby("group").size(),
    "english": df[en].groupby("group").size(),
    "english_rated": df[en & rated].groupby("group").size(),
    "english_10plus_ratings": df[en & (df["rating_count"] >= 10)].groupby("group").size(),
    "mixed": df[df["title_lang"] == "mixed"].groupby("group").size(),
    "hindi": df[df["title_lang"] == "hi"].groupby("group").size(),
    "no_price": df[df["price_inr"].isna()].groupby("group").size(),
}).reindex(list(GROUPS)).fillna(0).astype(int)
report = {
    "merged_unique_asins": merged,
    "by_source_before_drops": dict(src_all),
    "drops": dict(drops),
    "template_drops_by_group": dict(template_groups),
    "pool_rows": len(df),
    "pool_by_source": df["sources"].value_counts().to_dict(),
    "pool_by_lang": df["title_lang"].value_counts().to_dict(),
    "by_group": tab.to_dict(orient="index"),
    "outside_18_groups_top": dict(other_cats.most_common(25)),
}
with open(os.path.join(out, "clean_report.json"), "w", encoding="utf-8") as fh:
    json.dump(report, fh, ensure_ascii=False, indent=1)
with open(os.path.join(out, "map_samples.txt"), "w", encoding="utf-8") as fh:
    for g in GROUPS:
        sub = df[(df["group"] == g) & en]
        fh.write(f"== {g} ({len(sub)} english)\n")
        for _, r in sub.sample(min(20, len(sub)), random_state=7).iterrows():
            fh.write(f"   [{r['sources']}] {r['category_l2']} :: {r['title'][:110]}\n")
        special = sub[sub["category_l2"].isin(["Smartphones", "Laptops", "Gift Cards"])]
        fh.write(f"   -- rule-placed: {special['category_l2'].value_counts().to_dict()}\n")

print(json.dumps({k: v for k, v in report.items() if k not in ("by_group", "outside_18_groups_top")}, ensure_ascii=False, indent=1))
print(tab.to_string())
