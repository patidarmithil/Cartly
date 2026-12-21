"""Step 2.4: what A and B really hold for books, grocery, digital goods, mobiles and laptops.

Counts rows by source category and by title keyword, with the share that has a rupee price,
an English title and a rating count, and prints a few example titles for each bucket.

Usage: python -I -X utf8 s24_sources.py <data/raw dir>
"""
import sys, csv, re, os, collections, random

csv.field_size_limit(10**9)
raw = sys.argv[1]
random.seed(7)
ASIN = re.compile(r"/dp/([A-Z0-9]{10})(?:[/?]|$)")
DEVA = re.compile(r"[ऀ-ॿ]")

B_CATS = {
    "grocery": {"स्नैक फूड", "कॉफी, टी और पेय पदार्थ", "किराना और स्वादिष्ट फूड्स", "SnS_Breakfast&Spreads", "SnS_Tea_Coffee"},
    "software": {"सॉफ्टवेयर"},
    "games": {"Consoles", "Gamezone"},
    "laptops": {"लैपटॉप"},
    "tablets": {"टैबलेट"},
    "computers": {"कंप्यूटर और सहायक उपकरण", "कंप्यूटर एक्सेसरी", "कंपोनेंट", "मॉनीटर", "एक्सटर्नल डिवाइस और डेटा स्टोरेज",
                  "नेटवर्किंग उपकरण", "प्रिंटर", "डेस्कटॉप", "प्मेमोरी कार्ड"},
    "mobiles": {"मोबाइल और एक्सेसरी", "मोबाइल एक्सेसरी", "सेल फोन केस और कवर", "स्‍क्रीन गार्ड", "सेल फोन पोर्टेबल पावर बैंक"},
    "office": {"ऑफिस के प्रोडक्ट"},
}
A_CATS = {"grocery": {"grocery & gourmet foods"}}
KEYWORDS = {
    "kw_gift_card": re.compile(r"\b(e-?gift ?card|gift ?card|gift voucher|ई-गिफ्ट|गिफ्ट कार्ड)", re.I),
    "kw_book": re.compile(r"\b(paperback|hardcover|kindle edition|पेपरबैक|हार्डकवर)\b", re.I),
    "kw_laptop": re.compile(r"\b(laptop|notebook pc|macbook|chromebook|लैपटॉप)\b", re.I),
    "kw_smartphone": re.compile(r"\b(\d+ ?gb ram|smartphone|स्मार्टफोन|iphone \d+ ?(pro|plus|\()|5g\b.*\bstorage)", re.I),
    "kw_stationery": re.compile(r"\b(ball ?pen|gel pen|notebook|diary|stapler|pencil|sticky notes|highlighter|नोटबुक|पेन)\b", re.I),
    "kw_software": re.compile(r"\b(antivirus|microsoft 365|office 20\d\d|windows 1[01]|activation key|quick heal|tally)\b", re.I),
}


def num(s):
    try:
        return float((s or "").replace("₹", "").replace(",", "").strip())
    except ValueError:
        return 0.0


stats = collections.defaultdict(collections.Counter)
egs = collections.defaultdict(list)


def add(bucket, title, price, rated):
    c = stats[bucket]
    c["rows"] += 1
    en = not DEVA.search(title)
    c["price"] += price
    c["english"] += en
    c["english_price"] += en and price
    c["english_price_rated"] += en and price and rated
    if len(egs[bucket]) < 8 or random.random() < 0.002:
        (egs[bucket].append if len(egs[bucket]) < 8 else lambda t: egs[bucket].__setitem__(random.randrange(8), t))(title[:110])


seen = set()
with open(os.path.join(raw, "a_lokeshparab", "Amazon-Products.csv"), encoding="utf-8-sig", errors="replace", newline="") as fh:
    for r in csv.DictReader(fh):
        m = ASIN.search(r["link"] or "")
        if not m or m.group(1) in seen:
            continue
        seen.add(m.group(1))
        t = r["name"] or ""
        price = num(r["actual_price"]) > 0 or num(r["discount_price"]) > 0
        rated = num(r["no_of_ratings"]) > 0
        for g, cats in A_CATS.items():
            if r["main_category"] in cats:
                add("A:" + g, t, price, rated)
        if r["sub_category"] == "All Electronics":
            add("A:all_electronics", t, price, rated)
        for k, rx in KEYWORDS.items():
            if rx.search(t):
                add("A:" + k, t, price, rated)

with open(os.path.join(raw, "b_asaniczka", "amz_in_total_products_data_processed.csv"), encoding="utf-8-sig", errors="replace", newline="") as fh:
    for r in csv.DictReader(fh):
        t = r["title"] or ""
        price = num(r["price"]) > 0
        rated = num(r["reviews"]) > 0
        for g, cats in B_CATS.items():
            if r["categoryName"] in cats:
                add("B:" + g, t, price, rated)
        for k, rx in KEYWORDS.items():
            if rx.search(t):
                add("B:" + k, t, price, rated)

print("bucket\trows\tprice\tenglish\tenglish+price\tenglish+price+rated")
for b in sorted(stats):
    c = stats[b]
    print(f"{b}\t{c['rows']}\t{c['price']}\t{c['english']}\t{c['english_price']}\t{c['english_price_rated']}")
for b in sorted(egs):
    print("==", b)
    for t in egs[b]:
        print("   ", t)
