"""Step 3.1: rule attributes. Title (and, for books, the record) -> brand, colours, material, gender, sizes,
numeric specs, pack sizes and each group's `attrs`, using lexicons and regular expressions only.

Usage: python -I -X utf8 s31_rules.py <catalog_base.parquet> <pool.parquet> <out dir>
Writes attrs_rules.parquet, attrs_rules_report.json and attrs_rules_samples.txt.

Rules are exact but shallow: a field is left empty rather than guessed. The vision model (step 3.4)
fills the same fields later, and ranking treats agreement between the two as the stronger signal.
"""
import sys, re, json, os, collections

import pandas as pd

cat_path, pool_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)


def rx(words, flags=re.I):
    """Alternation over phrases, longest first, matched on word boundaries."""
    alts = sorted(set(words), key=len, reverse=True)
    return re.compile(r"(?<![a-z0-9])(" + "|".join(re.escape(w) for w in alts) + r")(?![a-z0-9])", flags)


def first(pattern, text, group=1):
    m = pattern.search(text)
    return m.group(group) if m else None


def num(s):
    try:
        return float(str(s).replace(",", ""))
    except (TypeError, ValueError):
        return None


def tidy(v):
    """Whole floats become ints so the JSON reads 8 rather than 8.0."""
    return int(v) if isinstance(v, float) and v.is_integer() else v


# ---------- brand ----------
GENERIC = {"men's", "mens", "men", "women's", "womens", "women", "unisex", "boys", "boy's", "girls", "girl's", "kids",
           "kid's", "adult", "generic", "the", "a", "an", "for", "pack", "set", "combo", "unisex-adult",
           "unisex-child", "baby", "&", "-", "|", "with", "and", "of", "in", "by", "renewed", "refurbished",
           "genric", "formerly", "sports", "premium", "latest", "flat"}
# leading words that come before the brand: "(Renewed) Redmi ...", "Original Samsung charger"
SKIP_LEAD = {"renewed", "refurbished", "original", "genuine", "new", "official"}
AMAZON_BRAND = re.compile(r"^amazon brand\s*[-–:]\s*", re.I)
SPLIT = re.compile(r"[\s,|:/]+")
STRIP = "®™()[]\"'.,;!*"
AFTER = {"for", "with", "compatible", "fits", "fit", "by", "to", "from", "and", "&"}


def lead_words(title, n=3):
    out = []
    for w in SPLIT.split(AMAZON_BRAND.sub("", title or "")):
        w = w.strip(STRIP)
        if w.lower().endswith("'s") and len(w) > 3:
            w = w[:-2]
        if not out and w.lower() in SKIP_LEAD:
            continue
        if w:
            out.append(w)
        if len(out) == n:
            break
    return out


# Big brands that accessory titles also name ("Back cover for Samsung ..."), so the counting rule below misses them.
KNOWN_BRANDS = [
    "Apple", "Samsung", "OnePlus", "Xiaomi", "Redmi", "Mi", "Poco", "Realme", "Oppo", "Vivo", "iQOO", "Motorola", "Nokia",
    "Google", "Nothing", "Honor", "Huawei", "Infinix", "Tecno", "itel", "Lava", "Micromax", "Asus", "Lenovo", "HP", "Dell",
    "Acer", "MSI", "Microsoft", "Intel", "AMD", "Nvidia", "Logitech", "TP-Link", "D-Link", "Netgear", "Seagate",
    "Western Digital", "SanDisk", "Kingston", "Crucial", "Canon", "Nikon", "Sony", "CP Plus", "Fujifilm", "GoPro", "DJI",
    "Panasonic", "LG", "Philips", "JBL", "Bose", "Sennheiser", "boAt", "Noise", "Fire-Boltt", "boult", "pTron",
    "Zebronics", "Marshall", "Skullcandy", "Audio-Technica", "Amazfit", "Garmin", "Fitbit", "Xbox", "PlayStation",
    "Whirlpool", "Haier", "Godrej", "Voltas", "Daikin", "Lloyd", "Blue Star", "IFB", "Bosch", "Havells", "Bajaj",
    "Crompton", "Usha", "Orient", "Prestige", "Pigeon", "Butterfly", "Hawkins", "Milton", "Cello", "Borosil",
    "Kent", "Eureka Forbes", "Dyson", "Morphy Richards", "Kenstar", "Wonderchef", "Tata", "Mahindra", "Maruti",
    "Hyundai", "Honda", "Royal Enfield", "Hero", "TVS", "Yamaha", "Nike", "Adidas", "Puma", "Reebok", "Skechers",
    "ASICS", "New Balance", "Under Armour", "Bata", "Woodland", "Red Tape", "Levi's", "Wrangler", "Lee", "Pepe Jeans",
    "Allen Solly", "Van Heusen", "Peter England", "Louis Philippe", "Raymond", "Jack & Jones", "U.S. Polo Assn.",
    "Tommy Hilfiger", "Calvin Klein", "United Colors of Benetton", "Titan", "Fastrack", "Casio", "Fossil", "Timex", "Sonata", "Swiss Military",
    "Lakme", "Maybelline", "L'Oreal", "Nivea", "Dove", "Himalaya", "Mamaearth", "Biotique", "Lotus", "Colgate",
    "Gillette", "Nestle", "Cadbury", "Britannia", "Amul", "Haldiram's", "Tata Sampann", "Saffola", "Fortune",
    "Kellogg's", "Bru", "Nescafe", "Tropicana", "Dabur", "Patanjali", "Fisher-Price", "LEGO", "Hot Wheels", "Funskool",
    "Mattel", "Hasbro", "Pampers", "Huggies", "MamyPoko", "Johnson's", "Classmate", "Camlin", "Faber-Castell",
    "Parker", "Reynolds", "Cello", "Kaspersky", "Norton", "McAfee", "Quick Heal", "Bitdefender", "ESET", "K7",
    "Crocs", "Converse", "Hikvision", "Optimum Nutrition", "MuscleBlaze", "Lavie", "Caprese", "Wildcraft",
    "American Tourister", "Safari", "Skybags", "Campus", "Sparx", "Relaxo", "Liberty", "Mochi", "Cetaphil",
    "Minimalist", "Plum", "Bombay Shaving Company", "Ambrane", "Portronics", "Mivi", "Tupperware", "Solimo",
    "AmazonBasics", "Lifelong", "Agaro", "Inalsa", "Kuber Industries", "Pilgrim", "The Derma Co", "Nykaa",
    "Glucon-D", "Dr. Oetker", "Urban Platter", "Lenskart", "Vincent Chase", "Mokobara", "Bewakoof",
]


def type_words():
    """Single words that name a product type ("bangle", "laptop"); a title starting with one has no brand there."""
    return {w for ws in TYPES.values() for w in ws if " " not in w}


def build_brands(titles):
    """Brand lexicon from the whole pool, plus KNOWN_BRANDS.

    A word is a brand when it starts at least 3 titles and at least half of its appearances are at the start
    of a title: "Titan" qualifies, "Washing" or "Bamboo" (common inside titles) do not. Words right after
    "for" or "with" are not counted ("cover for Lenovo"). A two-word brand ("Red Tape", "Allen Solly")
    qualifies the same way on the word pair.
    """
    first1, first2, all1, all2, deep = (collections.Counter() for _ in range(5))
    casing = collections.defaultdict(collections.Counter)
    for t in titles:
        w = [x.strip(STRIP) for x in SPLIT.split(AMAZON_BRAND.sub("", t or "")) if x.strip(STRIP)]
        low = [x.lower() for x in w]
        free = [i for i in range(len(low)) if i == 0 or low[i - 1] not in AFTER]
        all1.update({low[i] for i in free})
        deep.update({low[i] for i in free if i >= 2})  # the second word is often the rest of a brand name
        all2.update({low[i] + " " + low[i + 1] for i in range(len(low) - 1)})
        lw = lead_words(t)
        if not lw:
            continue
        k1 = lw[0].lower()
        first1[k1] += 1
        casing[k1][lw[0]] += 1
        if len(lw) > 1:
            k2 = k1 + " " + lw[1].lower()
            first2[k2] += 1
            casing[k2][lw[0] + " " + lw[1]] += 1

    tw = type_words()

    def ok(k, single=True):  # a type word alone ("Bangle ...") is no brand, but can start one ("SUGAR Cosmetics")
        return (k not in GENERIC and not (single and k in tw) and len(k) >= 2 and re.match(r"[a-z]", k)
                and not k[0].isdigit())

    # words common inside titles ("wireless", "black", "band") are never guessed as a brand on their own
    common = {k for k, n in deep.items() if n >= 20 and first1[k] < 0.5 * all1[k]}
    brands = {}
    for k, n in first1.items():
        if n >= 3 and ok(k) and n >= 0.5 * all1[k]:
            brands[k] = casing[k].most_common(1)[0][0]
    for k, n in first2.items():
        a, b = k.split(" ", 1)
        if a in brands and b in common:  # "Shopnet Wireless ...": the brand is the first word
            continue
        if n >= 3 and ok(a, False) and b not in GENERIC and n >= 0.5 * all2[k] and (a not in brands or n >= 0.6 * first1[a]):
            brands[k] = casing[k].most_common(1)[0][0]
    known = {}
    for name in KNOWN_BRANDS:
        n = 2 if " " in name and "&" not in name else 1
        known[" ".join(lead_words(name, n)).lower()] = name
    singles = {k for k in known if " " not in k}
    for k in [k for k in brands if " " in k and k.split()[0] in singles and k not in known]:
        del brands[k]  # "Apple USB-C" is Apple
    brands.update(known)
    return brands, common


def brand_of(title, brands, common):
    """(brand, source). Source is "lexicon" for a known brand, "first_word" for an unknown leading word that
    is capitalised and not a common word; the second is a guess and ranks as one."""
    w = lead_words(title)
    if not w or w[0].lower() in GENERIC:
        return None, None
    if len(w) > 2 and w[1] == "&" and w[0][0].isupper() and w[2][0].isupper():  # "Jack & Jones"
        return f"{w[0]} & {w[2]}", "lexicon" if w[0].lower() in brands else "first_word"
    if len(w) > 1 and (w[0] + " " + w[1]).lower() in brands:
        return brands[(w[0] + " " + w[1]).lower()], "lexicon"
    if w[0].lower() in brands:
        return brands[w[0].lower()], "lexicon"
    k = w[0].lower()
    if w[0][0].isupper() and len(k) >= 2 and k not in common and k not in TYPE_WORDS and \
            re.fullmatch(r"[a-z][a-z0-9&+\-]*", k):
        return w[0], "first_word"
    # no brand at the start: a known brand among the first words ("Mens Casual Fastrack Watch"), never far into
    # the title, where "Noise Cancelling" or "Google TV" are features
    head = re.split(r"\b(?:for|compatible|suitable|fits)\b|[|,]", title, maxsplit=1, flags=re.I)[0]
    m = R_KNOWN.search(" ".join(head.split()[:5]))
    if m and not R_ACCESSORY.search(head):  # "S10E Case Samsung ..." is a case for a Samsung, not by it
        return KNOWN_CASE[m.group(0).lower()], "lexicon"
    return None, None


# ---------- colours ----------
COLOURS = {
    "black": "black", "jet black": "black", "white": "white", "off white": "cream", "off-white": "cream", "ivory": "cream",
    "cream": "cream", "grey": "grey", "gray": "grey", "charcoal": "grey", "ash": "grey", "silver": "silver",
    "red": "red", "maroon": "maroon", "wine": "maroon", "burgundy": "maroon", "pink": "pink", "rose": "pink",
    "magenta": "pink", "fuchsia": "pink", "peach": "peach", "coral": "peach", "orange": "orange", "rust": "orange",
    "yellow gold": "gold", "white gold": "gold", "yellow": "yellow", "mustard": "yellow", "lemon": "yellow", "gold": "gold", "golden": "gold", "rose gold": "gold",
    "beige": "beige", "khaki": "beige", "brown": "brown", "coffee": "brown", "chocolate": "brown", "tan": "tan",
    "camel": "tan", "green": "green", "olive": "olive", "mint": "green", "sea green": "green", "bottle green": "green",
    "teal": "teal", "turquoise": "teal", "aqua": "teal", "blue": "blue", "royal blue": "blue", "navy": "navy",
    "navy blue": "navy", "sky blue": "sky blue", "light blue": "sky blue", "denim": "blue", "purple": "purple",
    "violet": "purple", "lavender": "lavender", "lilac": "lavender", "multicolor": "multicolour",
    "multicolour": "multicolour", "multi-color": "multicolour", "multi-colour": "multicolour", "multi color": "multicolour",
    "multi colour": "multicolour", "transparent": "transparent", "clear": "transparent",
}
FAMILY = {"navy": "blue", "sky blue": "blue", "maroon": "red", "cream": "white", "olive": "green", "teal": "green",
          "lavender": "purple", "tan": "brown", "beige": "brown", "peach": "orange", "silver": "grey"}
R_COLOUR = rx(COLOURS)
NO_COLOUR_GROUPS = {"books", "grocery", "digital"}
# words that look like colours but are not, in these phrases
NOT_COLOUR = re.compile(r"\b(black pepper|white tea|green tea|red chilli|orange juice|gold plated|rose water|clear vision|"
                        r"silver plated|gold coin|black friday|blue ?tooth|white ?board|red ?mi|clear ?view|ash ?gourd|"
                        r"wine glass|red tape|blue light|white dial|black dial|gold ?finish|silver ?jewell?ery|golden ?temple)\b", re.I)


def colours_of(title, brand):
    t = title
    if brand and t.lower().startswith(brand.lower()):
        t = t[len(brand):]
    t = NOT_COLOUR.sub(" ", t)
    seen = []
    for m in R_COLOUR.finditer(t):
        c = COLOURS[m.group(1).lower()]
        if c not in seen:
            seen.append(c)
    return seen[:3]


# ---------- material, gender, size ----------
MATERIALS = {
    "cotton": "cotton", "pure cotton": "cotton", "cotton blend": "cotton blend", "polyester": "polyester",
    "poly cotton": "cotton blend", "linen": "linen", "silk": "silk", "art silk": "art silk", "wool": "wool",
    "woollen": "wool", "rayon": "rayon", "viscose": "viscose", "denim": "denim", "georgette": "georgette",
    "chiffon": "chiffon", "crepe": "crepe", "satin": "satin", "velvet": "velvet", "lycra": "lycra", "spandex": "lycra",
    "fleece": "fleece", "modal": "modal", "chanderi": "chanderi", "khadi": "khadi", "net": "net",
    "leather": "leather", "genuine leather": "leather", "faux leather": "faux leather", "pu leather": "faux leather",
    "vegan leather": "faux leather", "suede": "suede", "canvas": "canvas", "mesh": "mesh", "nylon": "nylon",
    "rubber": "rubber", "eva": "eva", "pvc": "pvc", "stainless steel": "stainless steel", "steel": "steel",
    "aluminium": "aluminium", "aluminum": "aluminium", "cast iron": "cast iron", "iron": "iron", "copper": "copper",
    "brass": "brass", "glass": "glass", "borosilicate": "glass", "ceramic": "ceramic", "porcelain": "ceramic",
    "plastic": "plastic", "silicone": "silicone", "wood": "wood", "wooden": "wood", "bamboo": "bamboo",
    "sheesham": "wood", "teak": "wood", "engineered wood": "engineered wood", "mdf": "engineered wood",
    "marble": "marble", "jute": "jute", "microfiber": "microfibre", "microfibre": "microfibre", "tpu": "tpu",
    "polycarbonate": "polycarbonate", "alloy": "alloy", "sterling silver": "sterling silver", "925 silver": "sterling silver",
}
R_MATERIAL = rx(MATERIALS)
NO_MATERIAL_GROUPS = {"books", "grocery", "digital"}
FABRICS = {"cotton", "cotton blend", "polyester", "linen", "silk", "art silk", "wool", "rayon", "viscose", "denim",
           "georgette", "chiffon", "crepe", "satin", "velvet", "lycra", "fleece", "modal", "chanderi", "khadi", "net",
           "mesh", "canvas", "suede"}
SOFT_GROUPS = {"womens_clothing", "mens_clothing", "footwear", "bags_watches_accessories", "sports", "home_kitchen",
               "toys_baby"}


def material_of(title, group):
    """First material word, but fabric words only count in groups where fabric is a real property."""
    if group in NO_MATERIAL_GROUPS:
        return None
    for m in R_MATERIAL.finditer(title):
        v = MATERIALS[m.group(1).lower()]
        if v in FABRICS and group not in SOFT_GROUPS:
            continue
        if v == "net" and group not in ("womens_clothing", "mens_clothing"):
            continue
        return v
    return None

R_KIDS = re.compile(r"\b(boys?|girls?|kids?|kid's|child|children|toddlers?|infants?|baby|babies|junior)\b", re.I)
R_MEN = re.compile(r"\b(men|mens|men's|man|male|gents?|gentlemen|boys?)\b", re.I)
R_WOMEN = re.compile(r"\b(women|womens|women's|woman|ladies|lady|female|girls?|kurti|saree|sari|lehenga)\b", re.I)
R_UNISEX = re.compile(r"\b(unisex|men\s*(and|&|/)\s*women|women\s*(and|&|/)\s*men|boys\s*(and|&)\s*girls)\b", re.I)
GENDER_GROUPS = {"womens_clothing", "mens_clothing", "footwear", "bags_watches_accessories", "jewellery", "sports",
                 "beauty", "toys_baby"}


def gender_of(title, group):
    if group not in GENDER_GROUPS:
        return None
    if R_UNISEX.search(title):
        return "unisex"
    kids = bool(re.search(r"\b(boys?|girls?|kids?|kid's|child|children|toddlers?|infants?|baby|babies|junior)\b", title, re.I))
    men = bool(re.search(r"\b(men|mens|men's|man|male|gents?)\b", title, re.I))
    women = bool(re.search(r"\b(women|womens|women's|woman|ladies|lady|female|kurti|saree|sari|lehenga)\b", title, re.I))
    if kids and not men and not women:
        return "kids"
    if men and women:
        return "unisex"
    if men:
        return "men"
    if women:
        return "women"
    return {"womens_clothing": "women", "mens_clothing": "men"}.get(group)


R_SIZE_CLOTH = re.compile(r"(?<![A-Za-z0-9])(XXS|XS|S|M|L|XL|XXL|XXXL|2XL|3XL|4XL|5XL|6XL|Small|Medium|Large|"
                          r"X-Large|XX-Large|Free Size)(?![A-Za-z0-9])")
R_SIZE_IN_BRACKETS = re.compile(r"[\(\[,]([^)\]]{0,60})[\)\]]")
R_WAIST = re.compile(r"\b(2[6-9]|3[0-9]|4[0-6])\s?(?:W\b|waist|\"|-?inch)", re.I)
R_SHOE = re.compile(r"\b(?:UK|IND|India)[\s-]?(\d{1,2}(?:\.5)?)\b|\b(\d{1,2}(?:\.5)?)\s?(?:UK|IND)\b", re.I)
SIZE_NAME = {"small": "S", "medium": "M", "large": "L", "x-large": "XL", "xx-large": "XXL", "2xl": "XXL", "3xl": "XXXL",
             "free size": "Free Size"}


def cloth_size(title):
    for inner in R_SIZE_IN_BRACKETS.findall(title):  # sizes almost always sit in brackets; bare S/M/L in prose do not
        m = R_SIZE_CLOTH.search(inner)
        if m:
            s = m.group(1)
            return SIZE_NAME.get(s.lower(), s.upper() if len(s) <= 4 else s)
    m = re.search(r"\b(Free Size)\b", title, re.I)
    return "Free Size" if m else None


# ---------- numbers ----------
# RAM forms seen in titles: "8GB RAM", "16GB DDR4", "8GB Unified Memory", "(8GB, 512GB SSD)", "16GB, 1TB SSD",
# "8 GB LPDDR4X SDRAM/256 GB SSD", and phones' "12GB+256GB" or "6+128 GB"
R_RAM = re.compile(r"\b(\d{1,2})\s?GB\s?(?:LP)?(?:DDR\d\w?\s?)?(?:Unified\s)?(?:RAM|Memory)\b|"
                   r"\(\s*(?:[^,()]+,\s*)?(\d{1,2})\s?GB\s?(?:RAM)?\s*[,+/]\s*\d{2,4}\s?(?:GB|TB)|"
                   r"\b(\d{1,2})\s?GB\s?(?:LP)?DDR\d\w*|"
                   r"\b(\d{1,2})\s?GB\b[^,/+]{0,12}[,/+]\s*\d{1,4}\s?(?:GB|TB)\s?(?:SSD|HDD|eMMC|UFS)|"
                   r"\b(\d{1,2})\s?(?:GB)?\s?\+\s?\d{2,4}\s?GB\b", re.I)
R_STORAGE = re.compile(r"\b(\d{2,4}|[12])\s?(GB|TB)\s?(?:PCIe\s?|NVMe\s?|M\.2\s?)*(SSD|HDD|eMMC|UFS|Storage|ROM)\b|"
                       r"\d{1,2}\s?(?:GB\s?(?:RAM)?\s*[,+/]|\+)\s*(\d{2,4})\s?(GB|TB)\b", re.I)
R_INCH = re.compile(r"(\d{1,3}(?:\.\d{1,2})?)\s?(?:-|\s)?(?:inch(?:es)?|\"|”|'')", re.I)
R_CM_INCH = re.compile(r"\b(\d{2,3}(?:\.\d{1,2})?)\s?cm\s*\(\s*(\d{2,3}(?:\.\d)?)\s?(?:inch(?:es)?|\"|”)", re.I)
R_MAH = re.compile(r"\b(\d{3,5})\s?mAh\b", re.I)
R_MP = re.compile(r"\b(\d{1,3}(?:\.\d)?)\s?MP\b", re.I)
R_5G = re.compile(r"\b5G\b")
R_WATT = re.compile(r"\b(\d{1,5}(?:\.\d)?)\s?(?:W|Watts?)\b", re.I)
R_LITRE = re.compile(r"\b(\d{1,3}(?:\.\d{1,2})?)\s?(?:L|Ltr|Ltrs|Litres?|Liters?)\b", re.I)
R_ML = re.compile(r"\b(\d{1,4}(?:\.\d)?)\s?(?:ml|millilit(?:re|er)s?)\b", re.I)
R_WEIGHT = re.compile(r"\b(\d{1,4}(?:\.\d{1,3})?)\s?(kg|kgs|kilograms?|g|gm|gms|grams?)\b", re.I)
R_PACK = re.compile(r"\b(?:pack|set|combo|box)\s?of\s?(\d{1,3})\b|\b(\d{1,3})\s?(?:pcs|pieces|pc|pack|count|units|pairs?|N)\b"
                    r"|\b(\d{1,3})\s?x\s?\d", re.I)
R_HOURS = re.compile(r"\b(\d{1,3})\s?\+?\s?(?:hrs?|hours?)\b", re.I)
R_AGE = re.compile(r"\b(\d{1,2})\s?(?:-|to)\s?(\d{1,2})\s?(years?|yrs?|months?|m)\b|\b(\d{1,2})\s?\+\s?(years?|yrs?|months?)\b|"
                   r"\b(?:age[sd]?|for)\s(\d{1,2})\s?\+", re.I)
R_MM = re.compile(r"\b(\d{1,2}(?:\.\d)?)\s?mm\b", re.I)
R_PRICE_FACE = re.compile(r"(?:₹|rs\.?|inr)\s?(\d[\d,]{1,6})", re.I)
R_YEARS = re.compile(r"\b(\d{1,2})\s?(?:-\s?)?(?:years?|yrs?)\b|\b(12|24|36)[\s-]?months?\b", re.I)
R_DEVICES = re.compile(r"\b(\d{1,2})\s?(?:-\s?)?(?:devices?|users?|pcs?|pc's|persons?|people|macs?)\b", re.I)


def in_range(v, lo, hi):
    v = num(v)
    return tidy(v) if v is not None and lo <= v <= hi else None


def ram_gb(t):
    m = R_RAM.search(t)
    return in_range(next(g for g in m.groups() if g), 1, 128) if m else None


def storage(t):
    m = R_STORAGE.search(t)
    if not m:
        return None, None
    if m.group(1):
        v, unit, kind = num(m.group(1)), m.group(2).upper(), m.group(3).upper()
    else:
        v, unit, kind = num(m.group(4)), m.group(5).upper(), None
    gb = v * 1024 if unit == "TB" else v
    kind = kind if kind in ("SSD", "HDD", "EMMC", "UFS") else None
    return (tidy(gb) if 8 <= gb <= 8192 else None), (kind.replace("EMMC", "eMMC") if kind else None)


def screen_inches(t, lo=3, hi=100):
    m = R_CM_INCH.search(t)
    if m:
        return in_range(m.group(2), lo, hi)
    m = R_INCH.search(t)
    return in_range(m.group(1), lo, hi) if m else None


R_NUTRIENT = re.compile(r"\s*(?:of\s+)?(?:whey\s+)?(?:protein|bcaas?|carbs?|net carb|sugar|fat|fibre|fiber|"
                        r"creatine|caffeine|eaas?|per\s|/\s?serving)", re.I)


def weight_g(t):
    """The largest weight in the title: the pack size, not "24 g protein per scoop"."""
    best = None
    for m in R_WEIGHT.finditer(t):
        if R_NUTRIENT.match(t[m.end():m.end() + 25]):  # "26g of protein", "7g BCAAs", "1g net carb"
            continue
        v = num(m.group(1))
        if m.group(2).lower().startswith("k"):
            v *= 1000
        elif re.fullmatch(r"\d\.\d{3}", m.group(1)):  # "1.425g" is a kilogram figure written with g
            v *= 1000
        if 1 <= v <= 50000 and (best is None or v > best):
            best = v
    return tidy(round(best, 1)) if best else None


def largest_ml(t):
    vals = [num(x) for x in R_ML.findall(t)]
    vals += [num(x) * 1000 for x in R_LITRE.findall(t) if num(x) and num(x) <= 30]
    vals = [v for v in vals if v and 5 <= v <= 30000]
    return tidy(max(vals)) if vals else None


R_MULTI = re.compile(r"\b(\d{1,2})\s?[x×]\s?(\d+(?:\.\d+)?)\s?(kg|kgs|g|gm|gms|grams?|ml|l|ltr|litres?)\b", re.I)


def pack_count(t):
    m = R_PACK.search(t)
    if not m:
        return None
    return in_range(next(g for g in m.groups() if g), 2, 500)


def age_range(t):
    m = R_AGE.search(t)
    if not m:
        return None
    if m.group(1):
        lo, hi, unit = num(m.group(1)), num(m.group(2)), m.group(3).lower()
        if unit.startswith("m"):
            return f"{tidy(lo)}-{tidy(hi)} months"
        return f"{tidy(lo)}-{tidy(hi)} years" if lo < hi <= 18 else None
    if m.group(4):
        return f"{m.group(4)}+ {'months' if m.group(5).lower().startswith('m') else 'years'}"
    return f"{m.group(6)}+ years" if num(m.group(6)) <= 18 else None


def fits_after_for(t, maxlen=60):
    """'Back Cover for Samsung Galaxy M31 (Black)' -> 'Samsung Galaxy M31'."""
    m = re.search(r"\b(?:for|compatible with|compatible for)\s+(.+)", t, re.I)
    if not m:
        return None
    s = re.split(r"\s[|(\[]|[|(\[,]|\s[-–]\s|\s(?:with|and|by)\s", m.group(1))[0].strip(" .-")
    c = R_COLOUR.search(s)
    s = s[:c.start()].strip(" .-") if c and c.start() >= 3 else s
    return s[:maxlen] if len(s) >= 3 and re.search(r"[A-Za-z]", s) else None


# ---------- per-group type lexicons (first phrase found in the title wins; earlier position wins) ----------
TYPES = {
    "womens_clothing": ["kurta set", "kurta", "kurti", "saree", "lehenga", "salwar", "anarkali", "dupatta", "palazzo",
                        "leggings", "jeggings", "dress", "gown", "top", "t-shirt", "tshirt", "shirt", "blouse", "tunic",
                        "jeans", "trousers", "pants", "shorts", "skirt", "jumpsuit", "co-ord set", "night suit",
                        "nightdress", "nighty", "pyjama", "bra", "panty", "panties", "brief", "camisole", "shapewear",
                        "jacket", "sweater", "sweatshirt", "hoodie", "cardigan", "shrug", "coat", "blazer",
                        "track pants", "joggers", "swimsuit"],
    "mens_clothing": ["night suit", "kurta set", "kurta", "sherwani", "dhoti", "lungi", "t-shirt", "tshirt", "polo", "shirt", "jeans",
                      "trousers", "chinos", "pants", "shorts", "track pants", "joggers", "trunks", "brief", "boxers",
                      "boxer", "vest", "pyjama", "jacket", "sweater", "sweatshirt", "hoodie", "blazer", "suit", "coat",
                      "waistcoat", "nehru jacket", "socks", "thermal"],
    "footwear": ["running shoes", "walking shoes", "sports shoes", "training shoes", "sneakers", "loafers", "moccasins",
                 "formal shoes", "derby", "oxford", "brogues", "boots", "chelsea boots", "sandals", "slippers",
                 "flip flops", "flip-flops", "slides", "flats", "ballet flats", "heels", "wedges", "mules", "juttis",
                 "mojaris", "kolhapuri", "clogs", "crocs", "floaters", "school shoes", "casual shoes", "shoes"],
    "bags_watches_accessories": ["smartwatch", "watch", "sunglasses", "backpack", "laptop bag", "handbag", "sling bag",
                                 "tote bag", "tote", "clutch", "wallet", "purse", "duffle bag", "trolley bag", "suitcase",
                                 "luggage", "belt", "cap", "hat", "tie", "cufflinks", "scarf", "stole", "socks",
                                 "umbrella", "gloves", "bag"],
    "jewellery": ["necklace set", "necklace", "earrings", "jhumka", "jhumki", "studs", "bracelet", "bangles", "bangle",
                  "kada", "ring", "pendant", "chain", "mangalsutra", "anklet", "payal", "nose pin", "nose ring",
                  "maang tikka", "brooch", "choker", "jewellery set", "toe ring"],
    "mobiles": ["smartphone", "back cover", "flip cover", "case", "cover", "tempered glass", "screen protector",
                "screen guard", "camera lens protector", "power bank", "charger", "charging cable", "cable", "adapter",
                "car mount", "mobile holder", "mobile stand", "selfie stick", "pop socket", "earphones", "otg",
                "memory card", "stylus", "skin", "ring light"],
    "laptops_computers": ["laptop", "monitor", "keyboard", "mouse", "pen drive", "ssd", "hard disk", "hard drive",
                          "router", "printer", "webcam", "usb hub", "docking station", "graphics card", "motherboard",
                          "processor", "ram", "memory card", "tablet", "laptop stand", "laptop bag", "cooling pad",
                          "laptop table", "laptop backpack", "laptop skin", "screen protector", "screen guard",
                          "charger", "cleaning kit",
                          "ups", "cartridge", "toner", "ink", "wifi adapter", "extender", "cable", "adapter", "speaker",
                          "headset", "desktop", "mini pc", "development board", "headphones", "controller", "gamepad", "joystick", "tempered glass", "case", "cover"],
    "audio": ["soundbar", "home theatre", "home theater", "party speaker", "bluetooth speaker", "speaker",
              "neckband", "earbuds", "tws", "earphones", "headphones", "headset", "subwoofer", "amplifier",
              "microphone", "mic", "receiver", "turntable", "tweeter", "cable"],
    "tv_cameras_wearables": ["smart tv", "led tv", "tv", "television", "projector", "remote", "dslr", "mirrorless",
                             "action camera", "instant camera", "security camera", "cctv", "dash cam", "webcam",
                             "camera", "lens", "tripod", "gimbal", "ring light", "memory card", "battery", "charger",
                             "smartwatch", "smart watch", "fitness band", "fitness tracker", "smart ring",
                             "streaming stick", "fire tv stick", "set top box", "wall mount", "drone", "binoculars",
                             "camera bag", "flash", "filter", "microphone", "mount", "cleaning kit"],
    "home_kitchen": ["mixer grinder", "juicer", "blender", "air fryer", "microwave", "oven", "otg", "induction",
                     "gas stove", "pressure cooker", "rice cooker", "kettle", "toaster", "sandwich maker", "coffee maker",
                     "water purifier", "refrigerator", "washing machine", "dishwasher", "vacuum cleaner", "air purifier",
                     "humidifier", "air conditioner", "ac", "air cooler", "cooler", "fan", "room heater", "heater",
                     "geyser", "water heater", "iron", "chimney", "cookware set", "kadai", "tawa", "frying pan", "pan",
                     "lunch box", "water bottle", "bottle", "flask", "dinner set", "plates", "glasses", "mug", "cup",
                     "container", "storage box", "knife", "chopping board", "bedsheet", "bed sheet", "pillow",
                     "comforter", "blanket", "quilt", "towel", "curtains", "curtain", "cushion cover", "cushion",
                     "mattress", "carpet", "rug", "doormat", "lamp", "light", "bulb", "wall clock", "clock",
                     "showpiece", "vase", "photo frame", "shelf", "rack", "organizer", "table", "chair", "sofa",
                     "faucet", "hose", "detergent", "cleaner", "mop", "broom", "dustbin", "hanger", "trimmer", "drill", "tool kit"],
    "beauty": ["face wash", "cleanser", "moisturiser", "moisturizer", "serum", "sunscreen", "toner", "face mask",
               "sheet mask", "scrub", "body lotion", "lotion", "cream", "body wash", "shower gel", "soap", "shampoo",
               "conditioner", "hair oil", "hair serum", "hair mask", "hair colour", "hair color", "lipstick",
               "lip balm", "lip gloss", "kajal", "eyeliner", "mascara", "foundation", "concealer", "compact",
               "primer", "highlighter", "blush", "eyeshadow", "nail polish", "perfume", "deodorant", "body mist",
               "trimmer", "shaver", "razor", "epilator", "hair dryer", "straightener", "curler", "toothpaste",
               "toothbrush", "mouthwash", "sanitary pads", "diapers", "face pack", "gel", "oil", "powder"],
    "sports": ["cricket bat", "bat", "cricket ball", "football", "basketball", "volleyball", "badminton racket",
               "racket", "racquet", "shuttlecock", "tennis ball", "yoga mat", "mat", "dumbbells", "dumbbell",
               "kettlebell", "barbell", "weight plates", "resistance band", "skipping rope", "treadmill",
               "exercise cycle", "cycle", "bicycle", "helmet", "gloves", "goggles", "swimming cap", "skates",
               "skateboard", "carrom", "chess", "table tennis", "jersey", "track pants", "t-shirt", "shorts",
               "shoes", "protein", "gym bag", "water bottle", "tent", "sleeping bag", "camping"],
    "toys_baby": ["diapers", "baby wipes", "wipes", "feeding bottle", "sipper", "teether", "stroller", "pram",
                  "car seat", "baby carrier", "walker", "cradle", "crib", "baby bed", "bath tub", "baby lotion",
                  "baby oil", "baby shampoo", "baby powder", "rattle", "soft toy", "teddy", "doll", "action figure",
                  "puzzle", "board game", "building blocks", "blocks", "lego", "remote control car", "rc car",
                  "toy car", "car", "ride on", "tricycle", "play gym", "kitchen set", "art set", "colouring",
                  "educational", "game", "toy"],
    "car_bike": ["car cover", "body cover", "seat cover", "floor mats", "mats", "helmet", "dash cam", "car charger",
                 "phone holder", "mobile holder", "air freshener", "perfume", "vacuum cleaner", "tyre inflator",
                 "inflator", "car polish", "wax", "shampoo", "microfiber cloth", "cleaning", "led light", "headlight",
                 "bulb", "horn", "stereo", "speaker", "tweeter", "steering cover", "sun shade", "sunshade",
                 "bike cover", "riding gloves", "gloves", "jacket", "lock", "engine oil", "oil", "battery",
                 "wiper", "mirror", "guard", "crash guard", "bike", "intercom", "charging cable", "cable"],
    "stationery": ["pen", "pencil", "notebook", "diary", "planner", "marker", "highlighter", "eraser", "sharpener",
                   "scale", "geometry box", "stapler", "file", "folder", "sticky notes", "paper", "colours",
                   "crayons", "paint", "brush", "glue", "tape", "scissors", "calculator", "craft"],
    "grocery": ["basmati rice", "rice", "atta", "flour", "dal", "pulses", "oats", "muesli", "cornflakes", "cereal",
                "tea", "green tea", "coffee", "chocolate", "biscuits", "cookies", "chips", "namkeen", "snacks",
                "dry fruits", "almonds", "cashews", "walnuts", "raisins", "dates", "honey", "ghee", "oil", "sugar",
                "jaggery", "salt", "spices", "masala", "pickle", "sauce", "ketchup", "jam", "peanut butter",
                "noodles", "pasta", "juice", "syrup", "drink mix", "energy drink", "protein powder", "protein",
                "whey", "supplement", "capsules", "tablets", "seeds", "makhana", "candy", "sweets", "mouth freshener",
                "baby food"],
    "digital": ["gift card", "e-gift card", "antivirus", "internet security", "total security", "vpn", "microsoft 365",
                "office", "windows", "accounting software", "billing software", "software", "game", "subscription"],
}
R_TYPE = {g: rx(ws) for g, ws in TYPES.items()}
LAPTOP_ACCESSORY = {"laptop table", "laptop backpack", "laptop skin", "laptop stand", "laptop bag", "screen protector",
                    "screen guard", "tempered glass", "charger", "adapter", "cable", "cleaning kit", "cooling pad",
                    "case", "cover", "keyboard", "mouse"}
TYPE_WORDS = type_words()
# known brands found anywhere in the title head, matched in their own casing (or all capitals) so "Plum" the
# brand is not "plum" the colour; short names are left to the leading-word rule
KNOWN_CASE = {b.lower(): b for b in KNOWN_BRANDS}
R_ACCESSORY = re.compile(r"\b(cases?|covers?|protector|tempered|glass|charger|cable|adapter|strap|skin|holder|"
                         r"mount|stand|refill|replacement)\b", re.I)
FEATURE_BRANDS = {"Noise", "Intel", "Google", "Nothing", "Microsoft", "Nvidia", "Fortune", "Butterfly", "Lotus",
                  "Safari", "Minimalist", "Liberty", "Campus", "Wrangler", "Mahindra", "Apple"}
_KB = [b for b in KNOWN_BRANDS if len(b) >= 5 and b not in FEATURE_BRANDS]
R_KNOWN = re.compile(r"(?<![\w-])(" + "|".join(sorted({re.escape(b) for b in _KB} | {re.escape(b.upper()) for b in _KB},
                                                       key=len, reverse=True)) + r")(?![\w-])")


def type_of(title, group):
    r = R_TYPE.get(group)
    if not r:
        return None
    pre = re.split(r"\b(?:for|compatible|suitable)\b", title, maxsplit=1, flags=re.I)[0]
    head = re.split(r"\bwith\b|[,|(\[]| - ", pre, maxsplit=1, flags=re.I)[0]
    m = r.search(head) or r.search(pre)
    return m.group(1).lower().replace("tshirt", "t-shirt").replace("moisturizer", "moisturiser") if m else None


# ---------- group-specific lexicons ----------
R_PROCESSOR = re.compile(r"\b(core\s?i[3579]|core\s?ultra\s?[579]|ryzen\s?[3579]|celeron|pentium|athlon|"
                         r"apple\s?m[1-4](?:\s?(?:pro|max))?|m[1-4]\s?chip|snapdragon(?:\s?x\s?(?:elite|plus))?|"
                         r"mediatek\s?(?:helio|dimensity)?\s?\w*|dimensity\s?\d+|helio\s?\w+|exynos\s?\d+|"
                         r"unisoc\s?\w+|tensor\s?g\d|a1[4-8]\s?bionic|intel\s?n\d{3,4})\b", re.I)
R_GPU = re.compile(r"\b((?:nvidia\s?)?(?:geforce\s?)?(?:rtx|gtx)\s?\d{4}(?:\s?ti)?|radeon\s?\w*|intel\s?(?:iris\s?xe|uhd|arc))\b", re.I)
R_RES = re.compile(r"\b(8k|4k|ultra hd|uhd|full hd|fhd|hd ready|hd)\b", re.I)
RES_NAME = {"8k": "8K", "4k": "4K", "ultra hd": "4K", "uhd": "4K", "full hd": "Full HD", "fhd": "Full HD",
            "hd ready": "HD Ready", "hd": "HD Ready"}
R_PANEL = re.compile(r"\b(qled|oled|neo qled|mini led|nanocell|led|lcd)\b", re.I)
R_SMART_OS = re.compile(r"\b(google tv|android tv|android|webos|tizen|fire tv|vidaa|roku|coolita|smart)\b", re.I)
R_WIRELESS = re.compile(r"\b(wireless|bluetooth|tws|true wireless)\b", re.I)
R_WIRED = re.compile(r"\b(wired|3\.5\s?mm|aux)\b", re.I)
R_ANC = re.compile(r"\b(anc|active noise cancell?(?:ation|ing)|hybrid anc|noise cancell?(?:ation|ing))\b", re.I)
AUDIO_FORM = [("soundbar", "soundbar"), ("sound bar", "soundbar"), ("home theat", "home theatre"),
              ("party speaker", "speaker"), ("speaker", "speaker"), ("neckband", "neckband"), ("earbuds", "true wireless"),
              ("tws", "true wireless"), ("true wireless", "true wireless"), ("over-ear", "over-ear"),
              ("over ear", "over-ear"), ("on-ear", "on-ear"), ("on ear", "on-ear"), ("earphones", "in-ear"),
              ("in-ear", "in-ear"), ("in ear", "in-ear"), ("headphones", "over-ear"), ("headset", "over-ear")]
DIETS = {"vegan": "vegan", "sugar free": "sugar-free", "sugar-free": "sugar-free", "no added sugar": "no added sugar",
         "gluten free": "gluten-free", "gluten-free": "gluten-free", "jain": "jain", "keto": "keto",
         "organic": "organic", "vegetarian": "veg", "veg": "veg", "non-gmo": "non-gmo", "high protein": "high protein",
         "low fat": "low fat"}
R_DIET = rx(DIETS)
FLAVOURS = ["chocolate", "vanilla", "strawberry", "mango", "banana", "cafe mocha", "coffee", "masala", "mint",
            "lemon", "orange", "honey", "elaichi", "cardamom", "ginger", "tulsi", "rose", "caramel", "cookies and cream",
            "peri peri", "salted", "cheese", "tomato", "chilli", "pudina", "kesar", "saffron", "butterscotch", "unflavoured"]
R_FLAVOUR = rx(FLAVOURS)
METALS = {"925 sterling silver": "sterling silver", "sterling silver": "sterling silver", "925 silver": "sterling silver",
          "silver": "silver", "18k gold": "gold", "14k gold": "gold", "22k gold": "gold", "solid gold": "gold",
          "yellow gold": "gold", "white gold": "gold", "rose gold": "gold", "brass": "brass", "copper": "copper",
          "alloy": "alloy", "stainless steel": "stainless steel", "titanium": "titanium", "oxidised": "oxidised metal",
          "oxidized": "oxidised metal", "german silver": "german silver", "platinum": "platinum"}
R_METAL = rx(METALS)
PLATINGS = {"gold plated": "gold", "gold-plated": "gold", "rose gold plated": "rose gold", "silver plated": "silver",
            "rhodium plated": "rhodium", "oxidised": "oxidised", "oxidized": "oxidised", "antique": "antique",
            "micron gold": "gold", "one gram gold": "gold", "1 gram gold": "gold"}
R_PLATING = rx(PLATINGS)
STONES = {"diamond": "diamond", "american diamond": "american diamond", "ad": "american diamond", "cz": "cubic zirconia",
          "cubic zirconia": "cubic zirconia", "zircon": "cubic zirconia", "kundan": "kundan", "polki": "polki",
          "pearl": "pearl", "pearls": "pearl", "ruby": "ruby", "emerald": "emerald", "sapphire": "sapphire",
          "crystal": "crystal", "swarovski": "crystal", "moissanite": "moissanite", "meenakari": "meenakari",
          "stone": "stone", "beads": "beads", "rudraksha": "rudraksha"}
R_STONE = rx(STONES)
SPORTS = {"cricket": "cricket", "football": "football", "badminton": "badminton", "tennis": "tennis",
          "table tennis": "table tennis", "basketball": "basketball", "volleyball": "volleyball", "yoga": "yoga",
          "gym": "gym", "fitness": "fitness", "running": "running", "cycling": "cycling", "swimming": "swimming",
          "boxing": "boxing", "hockey": "hockey", "skating": "skating", "camping": "camping", "hiking": "hiking",
          "trekking": "hiking", "chess": "chess", "carrom": "carrom", "golf": "golf", "squash": "squash",
          "martial arts": "martial arts", "karate": "martial arts"}
R_SPORT = rx(SPORTS)
VEHICLES = ["maruti", "suzuki", "swift", "baleno", "dzire", "ertiga", "brezza", "alto", "wagon r", "hyundai", "creta",
            "i20", "i10", "venue", "verna", "honda", "city", "amaze", "tata", "nexon", "punch", "tiago", "altroz",
            "harrier", "safari", "mahindra", "thar", "scorpio", "xuv", "bolero", "toyota", "innova", "fortuner",
            "kia", "seltos", "sonet", "renault", "kwid", "skoda", "volkswagen", "mg", "hector", "royal enfield",
            "classic 350", "bullet", "bajaj", "pulsar", "hero", "splendor", "tvs", "apache", "jupiter", "activa",
            "yamaha", "ktm", "duke", "ather", "ola"]
R_VEHICLE = rx(VEHICLES)
R_UNIVERSAL = re.compile(r"\buniversal\b|\ball (cars|bikes|vehicles|scooters|scooties)\b", re.I)
CERTS = {"isi": "ISI", "dot": "DOT", "ece": "ECE", "bis": "BIS"}
R_CERT = re.compile(r"\b(ISI|DOT|ECE|BIS)\b")
R_PLATFORM = re.compile(r"\b(windows|mac(?:os)?|android|ios|linux|playstation|xbox|nintendo|steam)\b", re.I)
R_DELIVERY = re.compile(r"\b(email delivery|e-?mail|voucher only|no cd|digital code|key card|cd|dvd|physical)\b", re.I)
GIFT_PLATFORM = re.compile(r"\b(amazon pay|amazon|flipkart|myntra|swiggy|zomato|google play|apple|itunes|netflix|"
                           r"spotify|steam|playstation|xbox|uber|ola|bookmyshow|croma|tanishq|lifestyle|westside|"
                           r"nykaa|big ?basket|makemytrip|starbucks|pvr)\b", re.I)


def group_attrs(t, g, row):
    """The group's `attrs` from config/category_profiles.yaml, as far as the title tells them."""
    a = {"type": type_of(t, g)}
    if g in ("womens_clothing", "mens_clothing"):
        a.update(fabric=material_of(t, g),
                 fit=first(re.compile(r"\b(slim|regular|relaxed|skinny|oversized|loose|straight|tapered|bootcut|"
                                      r"comfort|athletic|boxy)\s?fit\b|\b(skinny|straight|bootcut|flared|wide leg)\b", re.I), t, 0),
                 sleeve=first(re.compile(r"\b(full|half|short|long|3/4(?:th)?|three quarter|cap|puff|bell)[\s-]sleeves?\b|"
                                         r"\b(sleeveless)\b", re.I), t, 0),
                 neck=first(re.compile(r"\b(round|v|crew|polo|mandarin|collar(?:ed)?|boat|high|square|sweetheart|"
                                       r"henley|hooded)[\s-]neck\b", re.I), t, 0),
                 length=first(re.compile(r"\b(maxi|midi|mini|knee[\s-]length|ankle[\s-]length|calf[\s-]length|"
                                         r"floor[\s-]length|cropped|crop)\b", re.I), t, 0),
                 size=cloth_size(t), waist=in_range(first(R_WAIST, t), 26, 46) if g == "mens_clothing" else None)
        for k in ("fit", "sleeve", "neck", "length"):
            a[k] = a[k].lower().replace("sleeves", "sleeve") if a[k] else None
    elif g == "footwear":
        a.update(use=first(re.compile(r"\b(running|walking|training|gym|hiking|trekking|football|cricket|badminton|"
                                      r"tennis|basketball|formal|party|office|school|casual)\b", re.I), t),
                 closure=first(re.compile(r"\b(lace[\s-]?up|slip[\s-]?on|velcro|buckle|zip|strap)\b", re.I), t),
                 sole=first(re.compile(r"\b(eva|pu|tpr|rubber|phylon|memory foam)\s?(?:sole|outsole|midsole)\b", re.I), t),
                 size_uk=in_range(next((x for x in (R_SHOE.search(t) or [None, None]).groups() if x), None)
                                  if R_SHOE.search(t) else None, 1, 14))
        a = {k: (v.lower() if isinstance(v, str) else v) for k, v in a.items()}
    elif g == "bags_watches_accessories":
        dial = first(re.compile(r"\b(analog(?:ue)?|digital|chronograph|automatic|smart)\b", re.I), t)
        a.update(material=material_of(t, g),
                 capacity_litres=in_range(first(R_LITRE, t), 5, 120),
                 laptop_inches=screen_inches(t, 11, 18) if re.search(r"laptop", t, re.I) else None,
                 dial=dial.lower() if dial and a["type"] in ("watch", "smartwatch") else None,
                 strap=first(re.compile(r"\b(leather|metal|stainless steel|silicone|rubber|nylon|mesh|fabric|"
                                        r"chain)\s?(?:strap|band|bracelet)\b", re.I), t))
    elif g == "jewellery":
        mt, pl, st = first(R_METAL, t), first(R_PLATING, t), first(R_STONE, t)
        a.update(base_metal=METALS.get(mt.lower()) if mt else None, plating=PLATINGS.get(pl.lower()) if pl else None,
                 stone=STONES.get(st.lower()) if st else None,
                 style=first(re.compile(r"\b(traditional|ethnic|temple|antique|oxidi[sz]ed|contemporary|modern|"
                                        r"minimal(?:ist)?|western|bridal|party|daily wear|office)\b", re.I), t))
        if a["style"]:
            a["style"] = a["style"].lower()
    elif g == "mobiles":
        phone = row["category_l2"] == "Smartphones"
        gb, _ = storage(t)
        a.update(type="smartphone" if phone else a["type"], ram_gb=ram_gb(t) if phone else None,
                 storage_gb=gb if phone else None, battery_mah=in_range(first(R_MAH, t), 1000, 50000),
                 camera_mp=in_range(first(R_MP, t), 2, 300) if phone else None,
                 screen_inches=screen_inches(t, 4, 8) if phone else None,
                 has_5g=bool(R_5G.search(t)) if phone else None,
                 processor=first(R_PROCESSOR, t) if phone else None,
                 fits_model=None if phone else fits_after_for(t))
    elif g == "laptops_computers":
        # the source's "Laptops" sub-category also holds stands and cleaning kits: a laptop must show a spec
        laptop = row["category_l2"] == "Laptops" and bool(R_PROCESSOR.search(t) or ram_gb(t))
        gb, kind = storage(t)
        gpu = first(R_GPU, t)
        if a["type"] == "laptop":
            # "Laptop Charger for Surface", "Laptop Screw Set": the word names what it serves, not what it is.
            # A screen guard "for HP Victus Ryzen 5" names a processor too, so an accessory type wins over the spec.
            other = type_of(re.sub(r"\blaptops?\b", " ", t, flags=re.I), g)
            if other in LAPTOP_ACCESSORY:
                a["type"] = other
                laptop = False
            elif not (laptop or R_PROCESSOR.search(t) or ram_gb(t)):
                a["type"] = other or "laptop accessory"
        a.update(type="laptop" if laptop else a["type"], processor=first(R_PROCESSOR, t),
                 ram_gb=ram_gb(t), storage_gb=gb, storage_type=kind,
                 screen_inches=screen_inches(t, 7, 50),
                 gpu=gpu.upper().replace("NVIDIA ", "").replace("GEFORCE ", "") if gpu else None,
                 weight_class=None)
        m = re.search(r"\b(\d(?:\.\d{1,2})?)\s?kg\b", t, re.I)
        if laptop and m:
            w = num(m.group(1))
            a["weight_class"] = "under 1.5 kg" if w < 1.5 else "1.5 to 2 kg" if w <= 2 else "over 2 kg"
        if a["processor"]:
            a["processor"] = re.sub(r"\s+", " ", a["processor"]).strip()
    elif g == "audio":
        low = t.lower()
        form = next((f for k, f in AUDIO_FORM if k in low), None)
        wired = bool(R_WIRED.search(t))
        a.update(form=form, wireless=True if R_WIRELESS.search(t) else (False if wired else None),
                 noise_cancelling=True if R_ANC.search(t) else None,
                 battery_hours=in_range(first(R_HOURS, t), 2, 200) if R_WIRELESS.search(t) else None,
                 wattage=in_range(first(R_WATT, t), 1, 10000) if form in ("speaker", "soundbar", "home theatre") else None)
    elif g == "tv_cameras_wearables":
        tv = row["category_l2"] == "Televisions"
        res, panel, os_ = first(R_RES, t), first(R_PANEL, t), first(R_SMART_OS, t)
        a.update(type="tv" if tv else a["type"],
                 screen_inches=screen_inches(t, 15, 110) if tv or re.search(r"\b(monitor|projector)\b", t, re.I) else None,
                 resolution=RES_NAME.get(res.lower()) if res and (tv or re.search(r"projector|camera", t, re.I)) else None,
                 panel=panel.upper() if panel and tv else None,
                 smart_os=os_.lower() if os_ and tv else None,
                 megapixels=in_range(first(R_MP, t), 2, 200) if re.search(r"camera|cctv|cam\b", t, re.I) else None)
    elif g == "home_kitchen":
        a.update(capacity_litres=in_range(first(R_LITRE, t), 0.1, 1000), wattage=in_range(first(R_WATT, t), 5, 5000),
                 material=material_of(t, g),
                 size=first(re.compile(r"\b(single|double|queen|king|super king)(?:\s?size)?\b", re.I), t))
        if a["size"]:
            a["size"] = a["size"].lower()
        if a["capacity_litres"] is None:
            ml = in_range(first(R_ML, t), 50, 10000)
            a["capacity_litres"] = tidy(round(ml / 1000, 3)) if ml else None
    elif g == "beauty":
        a.update(volume_ml=in_range(first(R_ML, t), 1, 5000), weight_g=weight_g(t),
                 skin_or_hair_type=first(re.compile(r"\b(oily|dry|combination|sensitive|normal|acne[\s-]prone|"
                                                    r"all skin|frizzy|curly|straight|damaged|colou?red)\s?(?:skin|hair)?\b", re.I), t),
                 concern=first(re.compile(r"\b(anti[\s-]?ageing|anti[\s-]?aging|acne|pimples?|dark spots?|pigmentation|"
                                          r"tan removal|de-?tan|brightening|glow|hair ?fall|dandruff|hydrating|"
                                          r"oil control|sun protection|wrinkles?|dark circles|frizz)\b", re.I), t),
                 key_ingredient=first(re.compile(r"\b(vitamin [ace]|niacinamide|hyaluronic acid|salicylic acid|"
                                                 r"retinol|aloe vera|tea tree|charcoal|kojic acid|ceramides?|"
                                                 r"onion|argan|keratin|biotin|coconut|almond|saffron|kumkumadi|"
                                                 r"turmeric|neem|rose|green tea|spf\s?\d{2})\b", re.I), t),
                 pack_count=pack_count(t))
        for k in ("skin_or_hair_type", "concern", "key_ingredient"):
            a[k] = a[k].lower() if a[k] else None
    elif g == "sports":
        sp = first(R_SPORT, t)
        a.update(sport=SPORTS.get(sp.lower()) if sp else None,
                 level=first(re.compile(r"\b(beginner|intermediate|professional|pro|advanced|training|practice|"
                                        r"tournament|match)\b", re.I), t),
                 size=first(re.compile(r"\bsize\s?(\d|[SMLX]{1,3})\b", re.I), t),
                 material=material_of(t, g),
                 weight_kg=tidy(round(weight_g(t) / 1000, 2)) if weight_g(t) and re.search(r"\bkg", t, re.I) else None,
                 thickness_mm=in_range(first(R_MM, t), 2, 25) if re.search(r"\bmat\b", t, re.I) else None)
        if a["level"]:
            a["level"] = a["level"].lower()
    elif g == "toys_baby":
        a.update(age_range=age_range(t), pack_count=pack_count(t),
                 battery_needed=True if re.search(r"\b(battery operated|batteries|rechargeable|remote control)\b", t, re.I) else None,
                 skill=first(re.compile(r"\b(stem|educational|learning|motor skills?|puzzle|creative|montessori|"
                                        r"sensory|role play|pretend play|building)\b", re.I), t),
                 size=first(re.compile(r"\b(new ?born|nb|xs|small|medium|large|xl|xxl)\b(?=.*diaper)", re.I), t))
        if a["skill"]:
            a["skill"] = a["skill"].lower()
    elif g == "car_bike":
        v = first(R_VEHICLE, t)
        a.update(fits_vehicle="universal" if R_UNIVERSAL.search(t) else (fits_after_for(t) if v else None),
                 material=material_of(t, g),
                 certification=first(R_CERT, t))
    elif g == "stationery":
        a.update(pack_count=pack_count(t), size=first(re.compile(r"\b(A[3-6]|B5|letter|legal)\b"), t))
    elif g == "books":
        a.update(type=None, author=row["author"],
                 format=(row["book_format"] or "").split(" – ")[0].strip() or None,
                 year=in_range(first(re.compile(r"\b(1[5-9]\d\d|20[0-2]\d)\b"), row["book_format"] or ""), 1500, 2030),
                 pages=in_range(re.sub(r"\D", "", str(row["book_pages"] or "")) or None, 10, 5000),
                 language="English")
    elif g == "grocery":
        w = weight_g(t)
        vol = None if w else largest_ml(t)
        pc = pack_count(t)
        diets = []
        for m in R_DIET.finditer(t):
            d = DIETS[m.group(1).lower()]
            if d not in diets:
                diets.append(d)
        fl = first(R_FLAVOUR, t)
        multi = R_MULTI.search(t)  # "2 x 200 g": the total is 400 g
        if multi:
            n, each, u = int(multi.group(1)), num(multi.group(2)), multi.group(3).lower()
            each = each * 1000 if u.startswith("k") or u.startswith("l") else each
            total, is_weight = n * each, u.startswith(("k", "g"))
            pc = n
        else:
            total, is_weight = (w, True) if w else (vol, False)
        if total and total < 100 and re.search(r"protein|whey|bcaa|pre-?workout|creatine|gainer|isolate", t, re.I):
            total = w = vol = None  # supplement titles list grams per scoop; a real tub is far bigger
        a.update(pack_weight_g=w, pack_volume_ml=vol, pack_count=pc, diet=diets or None,
                 flavour=fl.lower() if fl else None)
        price = row["price_inr"]
        if price and total:
            big = total >= 100
            a["unit_price"] = round(price / total * (1000 if big else 100), 2)
            a["unit_price_per"] = ("kg" if is_weight else "litre") if big else ("100 g" if is_weight else "100 ml")
        else:
            a["unit_price"] = a["unit_price_per"] = None
    elif g == "digital":
        gift = row["category_l2"] == "Gift Cards"
        yrs = R_YEARS.search(t)
        if yrs:
            yrs = num(yrs.group(1)) if yrs.group(1) else num(yrs.group(2)) / 12
        dev = first(R_DEVICES, t)
        plat = first(GIFT_PLATFORM, t) if gift else first(R_PLATFORM, t)
        deliv = first(R_DELIVERY, t)
        a.update(type="gift card" if gift else a["type"], platform=plat.lower() if plat else None,
                 licence_years=None if gift else in_range(yrs, 0.08, 10), devices=None if gift else in_range(dev, 1, 100),
                 face_value=in_range(first(R_PRICE_FACE, t), 10, 100000) if gift else None,
                 delivery=("email" if re.search(r"mail|voucher|digital|code|no cd", deliv, re.I) else "physical") if deliv else None)
    return {k: v for k, v in a.items() if v is not None and v != []}


# ---------- run ----------
cat = pd.read_parquet(cat_path)
pool_titles = pd.read_parquet(pool_path, columns=["title", "title_lang"])
brands, common = build_brands(pool_titles.loc[pool_titles.title_lang != "hi", "title"].tolist())
del pool_titles
publishers = cat.loc[cat.category_l1 == "books", "brand_guess"]  # for books, step 2.8 put the publisher here

rows = []
for r in cat.itertuples(index=False):
    row = r._asdict()
    g, t = row["category_l1"], row["title"] or ""
    br, br_src = (row["brand_guess"], "publisher") if g == "books" else brand_of(t, brands, common)
    col = [] if g in NO_COLOUR_GROUPS else colours_of(t, br)
    attrs = group_attrs(t, g, row)
    rows.append(dict(
        asin=row["asin"], brand=br, brand_source=br_src,
        colors=col, color_family=sorted({FAMILY.get(c, c) for c in col}),
        material=material_of(t, g),
        gender=gender_of(t, g),
        pack_count=attrs.get("pack_count", None if g in ("books", "digital") else pack_count(t)),
        attrs=json.dumps(attrs, ensure_ascii=False, sort_keys=True),
        attr_count=len(attrs) - (1 if "type" in attrs else 0),
    ))
df = pd.DataFrame(rows)
df.to_parquet(os.path.join(out, "attrs_rules.parquet"), index=False)

# ---------- report ----------
joined = df.merge(cat[["asin", "category_l1", "title"]], on="asin")
report = {"rows": len(df), "brand_lexicon_size": len(brands), "per_group": {}}
for g, part in joined.groupby("category_l1", sort=False):
    n = len(part)
    keys = collections.Counter(k for s in part["attrs"] for k in json.loads(s))
    report["per_group"][g] = {
        "rows": n,
        "brand": round(part.brand.notna().mean(), 3),
        "brand_from_lexicon": round((part.brand_source == "lexicon").mean(), 3),
        "colors": round((part.colors.str.len() > 0).mean(), 3),
        "material": round(part.material.notna().mean(), 3),
        "gender": round(part.gender.notna().mean(), 3),
        "attrs": {k: round(v / n, 3) for k, v in keys.most_common()},
        "no_attr_beyond_type": round((part.attr_count == 0).mean(), 3),
    }
with open(os.path.join(out, "attrs_rules_report.json"), "w", encoding="utf-8") as fh:
    json.dump(report, fh, ensure_ascii=False, indent=1)
with open(os.path.join(out, "attrs_rules_samples.txt"), "w", encoding="utf-8") as fh:
    for g, part in joined.groupby("category_l1", sort=False):
        fh.write(f"== {g}\n")
        for _, x in part.sample(min(15, len(part)), random_state=11).iterrows():
            fh.write(f"  {x.title[:120]}\n    brand={x.brand} colors={list(x.colors)} material={x.material} "
                     f"gender={x.gender} attrs={x["attrs"]}\n")
print(json.dumps({g: {k: v for k, v in s.items() if k != "attrs"} | {"attrs": dict(list(s["attrs"].items())[:8])}
                  for g, s in report["per_group"].items()}, ensure_ascii=False, indent=1))
