"""Training data for Laya (Phase 5, step 5.2; docs/05-laya-decision-layer.md "Fine-tuning plan", docs/03 S10).

    python -I -X utf8 scripts/understand/build_laya_data.py [--rows 4400] [--seed 52] [--profile full]

Writes data/laya/{train,calib,dev,dev_unseen}.jsonl, check_sample.jsonl and report.json. Each row is the
`{state, questions, expected}` shape `laya.train.finetune` reads; the extra keys (id, tid, lang, intent, asin)
are for our own checks and are ignored by the trainer.

How a row is made
-----------------
A builder picks a real catalog product (never one in data/eval/g2/holdout_asins.json), a phrase family and a
language (about a quarter Hinglish), writes the message from the product's own facts (type, colour, brand,
gender, price band, material, occasion, name), invents the screen context the turn needs (results shown, the
last query, an open product, an uploaded photo), and sets every label from what it wrote. The state is built
the way the router will build it at run time: `rules.parse` on the message, then `state.build`. So the
"found" block carries the parser's real misses and mistakes, and the labels stay the truth.

Labels follow these rules (the near-misses are the point):

- intent: a full request after unrelated results is new_search; a short change to the results on screen
  ("only nike", "in blue", "cheaper ones") is refine; "cheapest first", "show more" is sort_or_page; "more like
  these" is similar_to, "show more" is sort_or_page; "which of these is best for X" and "1st or 2nd?" are
  compare; a question about a fact of shown or named products is product_question.
- reference: set only when a word points somewhere (it, this, these, the second one, isme, inme, a photo, a
  named model or title). "only nike" after results is refine with reference none.
- brand_role: a maker brand is made_by_brand (also "no nike", "boat vs jbl"); "with nike logo", "marvel print"
  is logo_or_print_on_item; "like nike but cheaper", "alternatives to nike" and "phones like the oneplus nord"
  are compared_against.
- visual_intent: true when the message names a colour, print, pattern, design or logo, points at a photo, or
  asks for more like a shown product in a group bought on looks (clothing, footwear, jewellery, bags).
- needs_explanation: true for "which should I", "is it worth", "suggest a good", "help me choose" and every
  compare; false for plain searches and fact questions.
- budget_strictness: 0 none; 1 "around", "cheap", "cheaper", "sasta"; 2 "under", "below", "ke andar", "tak";
  3 "strictly", "not a rupee over", "se upar bilkul nahi".
- specificity (new_search and refine only; refine counts the details of the last query too): 0 no product type,
  1 a type with at most one detail, 2 two or more details, 3 one named model or title.
- category_l1: labelled when the parser found no category (as at run time), and on 30% of the rest so the
  question is also seen with an easy state. Skipped when the product type sits in several groups and nothing in
  the message settles it. "unclear" for chit-chat, off-topic and vague requests.

Splits: 12% of phrase families go to dev_unseen only (does the model learn the task or the templates?). The
rest split by product: train 85%, calib 8% (temperature fitting in step 5.5, never trained on), dev 7%.
check_sample.jsonl is 300 rows across intents and languages for a hand check.
"""

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from backend.app import config  # noqa: E402
from backend.app.understand import state as st  # noqa: E402
from backend.app.understand.questions import QUESTIONS, pack  # noqa: E402
from backend.app.understand.rules import parse  # noqa: E402

VISUAL = {"mens_clothing", "womens_clothing", "footwear", "jewellery", "bags_watches_accessories"}
GENDERED = VISUAL | {"sports", "beauty"}
UNSEEN_SHARE = 0.12
HINGLISH_SHARE = 0.25

WEIGHTS = {  # builder -> share of rows; no intent under 5%, rare roles over-sampled (docs/05 step 3)
    "ns_detail": .14, "ns_explain": .04, "ns_vague": .05, "ns_exact": .05, "ns_logo": .07, "ns_compared": .06,
    "refine": .13, "sort": .06, "similar": .12, "question": .10, "compare": .07, "chitchat": .065, "oos": .065,
}

# ---------------------------------------------------------------- phrase banks

HI_COLOUR = {"black": ["kala", "kaala", "kaale"], "white": ["safed"], "blue": ["neela", "nila"], "red": ["laal", "lal"],
             "green": ["hara"], "yellow": ["peela"], "pink": ["gulabi"], "brown": ["bhura"], "gold": ["sunehra"]}
HI_TYPE = {"shoes": ["joote", "jootey"], "slippers": ["chappal"], "watch": ["ghadi"], "rice": ["chawal"],
           "sunglasses": ["chashma"], "book": ["kitab"], "novel": ["kitab"], "toy": ["khilona"]}
GENDER_EN = {"men": ["for men", "men's", "for my dad", "for my husband", "for my brother", "gents"],
             "women": ["for women", "women's", "ladies", "for my wife", "for my mom", "for my sister"],
             "kids": ["for kids", "kids", "for my son", "for my daughter"]}
GENDER_HI = {"men": ["mard ke liye", "papa ke liye", "bhai ke liye", "gents"],
             "women": ["ladies ke liye", "biwi ke liye", "mummy ke liye", "didi ke liye"],
             "kids": ["bachchon ke liye", "bete ke liye", "beti ke liye"]}
WRAP_EN = ["{q}", "{q}", "{q}", "show me {q}", "i want {q}", "looking for {q}", "need {q}", "find {q}",
           "{q} please", "any good {q}?", "search {q}", "can you show {q}"]
WRAP_HI = ["{q}", "{q} dikhao", "mujhe {q} chahiye", "koi {q} batao", "{q} chahiye", "{q} dikhao na",
           "acche se {q} dikhao", "{q} hai kya?"]

BUDGET = {  # strictness -> en, hi; {b} is a number
    1: (["around {b}", "about {b}", "roughly {b}", "near {b}", "cheap", "affordable", "budget friendly",
         "not too expensive", "at a low price", "somewhere around {b}"],
        ["{b} ke aas paas", "sasta", "kam daam me", "zyada mehnga nahi", "lagbhag {b}", "sasta sa"]),
    2: (["under {b}", "below {b}", "within {b}", "up to {b}", "less than {b}", "under rs {b}", "under ₹{b}",
         "budget {b}", "for under {b}"],
        ["{b} ke andar", "{b} tak", "{b} se kam", "{b} ke under", "{b} ke niche"]),
    3: (["strictly under {b}", "not a rupee over {b}", "max {b}, can't go above", "hard limit {b}",
         "under {b} only, strict budget", "must be below {b}", "absolutely nothing above {b}"],
        ["{b} se upar bilkul nahi", "sirf {b} tak, isse zyada nahi", "{b} max, strict budget hai",
         "{b} se upar ek rupaya bhi nahi"]),
}
NUMBERED = {k: ([p for p in en if "{b}" in p], [p for p in hi if "{b}" in p]) for k, (en, hi) in BUDGET.items()}

ORD_EN = ["first", "second", "third", "fourth", "last", "2nd", "3rd", "1st"]
ORD_HI = ["pehle", "doosre", "teesre", "aakhri", "2nd"]         # oblique: "doosre wale jaisa", "pehle wale ki"

LOGO_MARKS = ["nike", "adidas", "puma", "jordan", "marvel", "batman", "spiderman", "superman", "avengers",
              "disney", "mickey mouse", "ferrari", "bmw", "harley davidson", "coca cola", "pokemon", "naruto",
              "star wars", "hello kitty", "real madrid", "manchester united", "minecraft", "one piece"]
LOGO_TYPES = ["t-shirt", "hoodie", "sweatshirt", "cap", "backpack", "cover", "mug", "jacket", "shirt", "bedsheet",
              "socks", "water bottle", "keychain", "track pants", "shorts"]

USES = {"footwear": ["running", "office", "daily walks", "the gym"], "audio": ["the gym", "calls", "travel", "bass"],
        "laptops_computers": ["coding", "college", "video editing", "office work"],
        "mobiles": ["gaming", "the camera", "my parents", "long battery"], "beauty": ["oily skin", "dry skin",
        "daily use"], "home_kitchen": ["a small family", "daily cooking", "a small flat"], "books": ["beginners",
        "a 10 year old", "self improvement"], "sports": ["beginners", "home workouts"], "tv_cameras_wearables":
        ["a small bedroom", "vlogging", "fitness tracking"], "toys_baby": ["a 3 year old", "learning"],
        "mens_clothing": ["office", "a wedding", "summer"], "womens_clothing": ["office", "a wedding", "summer"],
        "car_bike": ["long drives", "my scooty"], "grocery": ["diabetics", "kids' tiffin"]}

# ---------------------------------------------------------------- helpers


class Ctx:
    def __init__(self, rng: random.Random, lang: str):
        self.rng, self.lang, self.ids = rng, lang, []

    def pick(self, family: str, en: list, hi: list | None = None):
        """One phrase; the family and index become part of the row's template id."""
        bank = hi if (self.lang == "hi" and hi) else en
        i = self.rng.randrange(len(bank))
        self.ids.append(f"{family}:{'hi' if bank is hi else 'en'}{i}")
        return bank[i]

    def chance(self, p: float) -> bool:
        return self.rng.random() < p


def nice_budget(rng, price: float) -> int:
    b = price * rng.uniform(1.05, 1.6)
    step = 50 if b < 500 else 100 if b < 2000 else 500 if b < 20000 else 5000
    return int(-(-b // step) * step)


def say_number(ctx: Ctx, b: int) -> str:
    r = ctx.rng.random()
    if ctx.lang == "hi" and b % 1000 == 0 and b < 100000 and r < 0.3:
        return f"{b // 1000} hazar"
    if b >= 1000 and b % 1000 == 0 and r < 0.35:
        return f"{b // 1000}k"
    if b >= 1000 and b % 500 == 0 and r < 0.45:
        return f"{b / 1000:g}k"
    if b >= 1000 and r < 0.55:
        return f"{b:,}"
    return str(b)


def budget_text(ctx: Ctx, b: int, strict: int | None = None):
    strict = strict or ctx.rng.choices([1, 2, 3], [0.25, 0.6, 0.15])[0]
    en, hi = BUDGET[strict]
    return ctx.pick(f"budget{strict}", en, hi).replace("{b}", say_number(ctx, b)), strict


def colour_word(ctx: Ctx, c: str) -> str:
    if ctx.lang == "hi" and c in HI_COLOUR and ctx.chance(0.7):
        return ctx.rng.choice(HI_COLOUR[c])
    return c


def type_word(ctx: Ctx, t: str) -> str:
    if ctx.lang == "hi" and t in HI_TYPE and ctx.chance(0.6):
        return ctx.rng.choice(HI_TYPE[t])
    return t


def gender_word(ctx: Ctx, g: str) -> str:
    return ctx.pick("gender", GENDER_EN[g], GENDER_HI[g])


def ordinal(ctx: Ctx) -> str:
    return ctx.pick("ord", ORD_EN, ORD_HI)


def short_title(title: str, n: int = 6) -> str:
    t = re.split(r"[(|,\[]", title)[0]
    return " ".join(t.split()[:n])


def noise(ctx: Ctx, text: str) -> str:
    r = ctx.rng.random()
    if r < 0.07:
        words = text.split()
        cand = [i for i, w in enumerate(words) if len(w) > 4 and w.isalpha()]
        if cand:
            i = ctx.rng.choice(cand)
            w = words[i]
            j = ctx.rng.randrange(1, len(w) - 2)
            words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
            text = " ".join(words)
    elif r < 0.12:
        text += ctx.rng.choice([" pls", " please", " bro", " yaar"] if ctx.lang == "hi" else [" pls", " please"])
    if ctx.chance(0.15):
        text = text[:1].upper() + text[1:]
    return re.sub(r"\s+", " ", text).strip()


def labels(intent, reference="none", brand_role="no_brand", visual=False, explain=False, budget=0, spec=None):
    out = {"intent": intent, "reference": reference, "brand_role": brand_role, "visual_intent": visual,
           "needs_explanation": explain, "budget_strictness": budget}
    if spec is not None:
        out["specificity"] = spec
    return out


# ---------------------------------------------------------------- products


class Catalog:
    def __init__(self, profile: str, rng: random.Random):
        ddir = config.data_dir(profile)
        lex = json.loads((ddir / "lexicon.json").read_text(encoding="utf-8"))
        self.types = {k: dict((g, s) for g, s in v) for k, v in lex["types"].items()}
        self.brands = {k: v for k, v in lex["brands"].items() if not v[3] and v[1] >= 20}
        holdout = set(json.loads((ROOT / "data/eval/g2/holdout_asins.json").read_text(encoding="utf-8")))
        cols = ["asin", "title", "category_l1", "brand", "price_inr", "colors", "gender", "material", "pattern",
                "occasion", "attrs", "author", "best_for"]
        df = pd.read_parquet(ddir / "catalog.parquet" if profile == "full" else ROOT / "data/catalog/catalog_lite.parquet",
                             columns=cols)
        df = df[~df.asin.isin(holdout) & df.price_inr.notna() & (df.price_inr > 0)]
        self.rng = rng
        self.by_group = {g: d.sample(frac=1.0, random_state=rng.randrange(1 << 30)).to_dict("records")
                         for g, d in df.groupby("category_l1")}
        self.pos = Counter()
        self.mobile_names = [re.split(r"(?i) by | with |\d+ ?gb", short_title(r["title"], 5))[0].strip()
                             for r in self.by_group.get("mobiles", [])
                             if re.match(r"^(samsung|redmi|oneplus|iqoo|vivo|oppo|realme|poco|apple|iphone|motorola|"
                                         r"nothing|google|lava|tecno|infinix)", r["title"].lower())
                             and self.type_of(r) == "smartphone"]
        self.mobile_names = [n for n in self.mobile_names if len(n.split()) >= 2]
        self.mobile_names = list(dict.fromkeys(self.mobile_names))
        self.book_titles = [(re.split(r"[:(|\[]", r["title"])[0].strip(), r["author"]) for r in self.by_group.get("books", [])]
        self.book_titles = [(t, a) for t, a in self.book_titles if 1 <= len(t.split()) <= 6 and t.isascii()]

    def product(self, group: str | None = None):
        """A product with a type the lexicon knows and that is filed in that type's groups."""
        groups = list(self.by_group)
        w = [len(self.by_group[g]) ** 0.5 for g in groups]
        for _ in range(200):
            g = group or self.rng.choices(groups, w)[0]
            rows = self.by_group[g]
            r = rows[self.pos[g] % len(rows)]
            self.pos[g] += 1
            t = self.type_of(r)
            if t:
                return {**r, "type": t, "share": self.types[t].get(g, 0.0)}
        raise RuntimeError("no product with a known type")

    def type_of(self, r):
        try:
            t = (json.loads(r["attrs"]) if isinstance(r["attrs"], str) else (r["attrs"] or {})).get("type")
        except (ValueError, AttributeError):
            t = None
        t = (t or "").lower().strip()
        if t not in self.types:
            t = parse(r["title"]).type or ""
        if t in self.types and self.types[t].get(r["category_l1"], 0) >= 0.2 and len(t.split()) <= 3:
            return t
        return None

    def brand_key(self, r):
        b = (r.get("brand") or "").lower().strip()
        return b if b in self.brands and self.brands[b][2] and r["category_l1"] in self.brands[b][2] else None


def facts(cat: Catalog, r) -> dict:
    cols = list(r.get("colors")) if r.get("colors") is not None else []
    occ = list(r.get("occasion")) if r.get("occasion") is not None else []
    bf = [b for b in (list(r.get("best_for")) if r.get("best_for") is not None else []) if len(b.split()) <= 3]
    return {"group": r["category_l1"], "type": r["type"], "share": r["share"], "brand": cat.brand_key(r),
            "colour": cols[0] if cols else None, "gender": r.get("gender") if r.get("gender") in GENDER_EN else None,
            "material": r.get("material") if isinstance(r.get("material"), str) and len(r["material"]) < 15 else None,
            "pattern": r.get("pattern") if r.get("pattern") in ("printed", "striped", "checked", "floral") else None,
            "occasion": occ[0] if occ and occ[0] in ("wedding", "party", "festive", "formal", "casual", "office") else None,
            "price": float(r["price_inr"]), "asin": r["asin"], "title": r["title"], "use": bf[0] if bf else None}


def cat_label(f, msg_has_gender=False):
    """The product's group, unless the type is split across groups and nothing settles it."""
    if f["share"] >= 0.6 or (msg_has_gender and f["group"] in GENDERED):
        return f["group"]
    return None


# ---------------------------------------------------------------- builders
# Each returns (message, context, labels, category label or None, asin or None).

def compose(ctx: Ctx, f: dict, k: int, allow=("colour", "gender", "brand", "budget", "occasion", "material",
                                               "pattern")):
    """A search phrase with k details drawn from the product's facts; returns phrase, details, budget level."""
    avail = [d for d in allow if (d == "budget") or f.get(d)]
    if "gender" in avail and f["group"] not in GENDERED:
        avail.remove("gender")
    if "colour" in avail and f["group"] not in VISUAL | {"home_kitchen", "mobiles", "audio", "sports", "toys_baby"}:
        avail.remove("colour")
    chosen = ctx.rng.sample(avail, min(k, len(avail)))
    t = type_word(ctx, f["type"])
    pre, post = [], []
    strict = 0
    if "colour" in chosen:
        pre.append(colour_word(ctx, f["colour"]))
    if "pattern" in chosen:
        pre.append(f["pattern"])
    if "brand" in chosen:
        if ctx.lang == "hi" and ctx.chance(0.3):
            t = f"{f['brand']} ka {t}"
        elif ctx.chance(0.2):
            post.append(f"by {f['brand']}")
        else:
            pre.append(f["brand"])
    if "material" in chosen:
        (pre if ctx.chance(0.6) else post).append(f["material"] if ctx.chance(0.6) else f"in {f['material']}")
    if "gender" in chosen:
        g = gender_word(ctx, f["gender"])
        (pre if g in ("men's", "women's", "ladies", "gents", "kids") else post).append(g)
    if "occasion" in chosen:
        post.append(f"for {f['occasion']}" if ctx.lang == "en" else f"{f['occasion']} ke liye")
    if "budget" in chosen:
        bt, strict = budget_text(ctx, nice_budget(ctx.rng, f["price"]))
        post.append(bt)
    phrase = " ".join(pre + [t] + post)
    return phrase, chosen, strict


def b_ns_detail(ctx, cat):
    f = facts(cat, cat.product())
    k = ctx.rng.choices([0, 1, 2, 3, 4], [0.12, 0.3, 0.3, 0.2, 0.08])[0]
    phrase, chosen, strict = compose(ctx, f, k)
    msg = ctx.pick("wrap", WRAP_EN, WRAP_HI).replace("{q}", phrase)
    context = {}
    if ctx.chance(0.35):                      # a fresh search after unrelated results
        other = facts(cat, cat.product())
        if other["group"] != f["group"]:
            context = {"has_results": True, "last_query": other["type"], "last_intent": "new_search"}
    lab = labels("new_search", brand_role="made_by_brand" if "brand" in chosen else "no_brand",
                 visual=bool({"colour", "pattern"} & set(chosen)), budget=strict, spec=1 if len(chosen) <= 1 else 2)
    return msg, context, lab, cat_label(f, "gender" in chosen), f["asin"]


def b_ns_explain(ctx, cat):
    f = facts(cat, cat.product())
    use = f["use"] if f["use"] and ctx.chance(0.5) else ctx.rng.choice(USES.get(f["group"], ["daily use"]))
    if ctx.lang == "hi":
        use = re.sub(r"^(the|a|an|my) ", "", use)
    t = type_word(ctx, f["type"])
    en = [f"which {t} is best for {use}?", f"suggest a good {t} for {use}", f"what should i look for in a {t}?",
          f"help me choose a {t} for {use}", f"which {t} should i buy for {use}?", f"is it worth buying a {t} for {use}?",
          f"what kind of {t} is good for {use}?", f"recommend a {t} for {use} and tell me why"]
    hi = [f"{use} ke liye konsa {t} best rahega?", f"{t} lena hai {use} ke liye, kya dekhna chahiye?",
          f"{use} ke liye accha {t} suggest karo", f"konsa {t} lu {use} ke liye?"]
    msg = ctx.pick("explain", en, hi)
    strict = 0
    if ctx.chance(0.3):
        bt, strict = budget_text(ctx, nice_budget(ctx.rng, f["price"]))
        msg = msg.rstrip("?") + " " + bt
    return msg, {}, labels("new_search", explain=True, budget=strict, spec=1 if strict == 0 else 2), \
        cat_label(f), f["asin"]


VAGUE = [  # (en, hi, group or None, explain)
    ("gift for my {rel}", "{rel} ke liye gift", None, False),
    ("something nice for my {rel}'s birthday", "{rel} ke birthday ke liye kuch accha", None, False),
    ("what should i gift my {rel}?", "{rel} ko kya gift du?", None, True),
    ("need something for my kitchen", "kitchen ke liye kuch chahiye", "home_kitchen", False),
    ("suggest something useful for college", "college ke liye kuch useful batao", None, True),
    ("what can i buy for diwali?", "diwali pe kya le sakte hai?", None, True),
    ("anything good?", "kuch accha dikhao", None, False),
    ("show me something trending", "kuch trending dikhao", None, False),
    ("help me find a gift", "gift dhoondhne me help karo", None, True),
    ("something for my car", "gaadi ke liye kuch", "car_bike", False),
    ("things for a new baby", "naye baby ke liye saaman", "toys_baby", False),
    ("i need stuff for my new flat", "naye ghar ke liye saaman chahiye", "home_kitchen", False),
    ("something to read", "padhne ke liye kuch", "books", False),
    ("i want to start working out, what do i need?", "workout shuru karna hai, kya chahiye?", "sports", True),
    ("show me some deals", "kuch offers dikhao", None, False),
    ("what's good for summer?", "garmi ke liye kya accha hai?", None, True),
    ("anniversary gift for my {rel}", "{rel} ke liye anniversary gift", None, False),
    ("something for my study table", "study table ke liye kuch", None, False),
    ("i need something for my trip", "trip ke liye kuch chahiye", None, False),
    ("what do i need for a newborn?", "newborn ke liye kya kya chahiye?", "toys_baby", True),
    ("best things to buy under {b}", "{b} ke andar kya le sakte hai", None, True),
    ("return gift ideas for a kids party", "bachchon ki party ke liye return gift", None, True),
    ("something for my skin", "skin ke liye kuch accha", "beauty", False),
    ("stuff for my bike", "bike ke liye saaman", "car_bike", False),
    ("housewarming gift ideas", "griha pravesh ke liye gift", "home_kitchen", True),
    ("i want to buy something for myself", "apne liye kuch lena hai", None, False),
    ("what's new?", "naya kya aaya hai?", None, False),
]
RELS = {"en": ["dad", "mom", "wife", "husband", "brother", "sister", "friend", "boss"],
        "hi": ["papa", "mummy", "biwi", "pati", "bhai", "didi", "dost"]}


def b_ns_vague(ctx, cat):
    i = ctx.rng.randrange(len(VAGUE))
    en, hi, group, explain = VAGUE[i]
    ctx.ids.append(f"vague:{i}")
    msg = (hi if ctx.lang == "hi" else en).replace("{rel}", ctx.rng.choice(RELS[ctx.lang]))
    strict = 0
    if "{b}" in msg:
        b = ctx.rng.choice([500, 1000, 1500, 2000, 3000, 5000])
        msg, strict = msg.replace("{b}", say_number(ctx, b)), 2
    elif ctx.chance(0.35):
        bt, strict = budget_text(ctx, ctx.rng.choice([500, 1000, 1500, 2000, 3000, 5000]))
        msg = msg.rstrip("?") + " " + bt
    return msg, {}, labels("new_search", explain=explain, budget=strict, spec=0), group or "unclear", None


def b_ns_exact(ctx, cat):
    if ctx.chance(0.5) and cat.mobile_names:
        name = ctx.rng.choice(cat.mobile_names).lower()
        ram = ctx.rng.choice(["", "", " 8/128", " 8gb 256gb", " 12gb ram"])
        en = [f"{name}{ram}", f"{name}{ram} price", f"show {name}{ram}", f"is {name} available?"]
        hi = [f"{name}{ram} dikhao", f"{name} ka price kya hai", f"{name}{ram} chahiye"]
        msg = ctx.pick("exact_phone", en, hi)
        q = "is " in msg or "kya hai" in msg
        return msg, {}, labels("product_question" if q else "new_search", reference="named_product" if q else "none",
                               brand_role="made_by_brand", budget=0, spec=None if q else 3), "mobiles", None
    title, author = ctx.rng.choice(cat.book_titles)
    title = title.lower()
    a = (author or "").lower() if isinstance(author, str) else ""
    en = [f"{title} book", f"{title} by {a}" if a else f"{title} paperback", f"{title} paperback", f"buy {title}"]
    hi = [f"{title} book chahiye", f"{title} kitab dikhao", f"{title} hindi me hai?"]
    msg = ctx.pick("exact_book", en, hi)
    return msg, {}, labels("new_search", budget=0, spec=3), "books", None


def b_ns_logo(ctx, cat):
    mark = ctx.rng.choice(LOGO_MARKS)
    t = ctx.rng.choice(LOGO_TYPES)
    groups = cat.types.get(t, {})
    group = max(groups, key=groups.get) if groups and max(groups.values()) >= 0.6 else None
    colour = ctx.rng.choice(["black", "white", "blue", "red", "grey", "navy"]) if ctx.chance(0.4) else None
    c = (colour_word(ctx, colour) + " ") if colour else ""
    en = [f"{c}{t} with {mark} logo", f"{c}{t} having {mark} design", f"{mark} print {c}{t}",
          f"{c}{t} with {mark} printed on it", f"{c}{t} with a {mark} graphic", f"{mark} themed {c}{t}",
          f"{c}{t} that has the {mark} logo on the front", f"{c}{t} with {mark} character"]
    hi = [f"{mark} wala design {c}{t}", f"{c}{t} jisme {mark} ka logo ho", f"{mark} print wala {c}{t}",
          f"{c}{t} {mark} ke design ke saath"]
    msg = ctx.pick("logo", en, hi)
    strict = 0
    if ctx.chance(0.25):
        bt, strict = budget_text(ctx, ctx.rng.choice([499, 799, 999, 1500, 2000]))
        msg += " " + bt
    details = 1 + bool(colour) + bool(strict)
    msg = ctx.pick("wrap", WRAP_EN, WRAP_HI).replace("{q}", msg)
    return msg, {}, labels("new_search", brand_role="logo_or_print_on_item", visual=True, budget=strict,
                           spec=1 if details <= 1 else 2), group, None


def b_ns_compared(ctx, cat):
    for _ in range(50):
        f = facts(cat, cat.product())
        if f["brand"] and cat.brands[f["brand"]][1] >= 60:
            break
    else:
        f["brand"] = "nike"
    b, t = f["brand"], type_word(ctx, f["type"])
    en = [(f"{t} like {b} but cheaper", 1), (f"alternatives to {b} {t}", 0), (f"cheaper alternative to {b} {t}", 1),
          (f"{t} as good as {b} but less expensive", 1), (f"something similar to {b} {t} at a lower price", 1),
          (f"{t} like {b} quality", 0), (f"any brand like {b} for {t}?", 0), (f"{b} type {t} but not {b}", 0)]
    hi = [(f"{b} jaisa {t} but sasta", 1), (f"{b} jaisa {t} kam daam me", 1), (f"{b} ke alawa {t} jo utna hi accha ho", 0),
          (f"{b} jaise {t} dikhao", 0)]
    msg, strict = ctx.pick("compared", en, hi)
    return msg, {}, labels("new_search", brand_role="compared_against", budget=strict, spec=1), cat_label(f), f["asin"]


def last_query(ctx: Ctx, f: dict):
    """The previous search: the product type with zero to two details (always in English, as typed earlier)."""
    sub = Ctx(ctx.rng, "en")
    k = ctx.rng.choice([0, 1, 1, 2])
    phrase, chosen, _ = compose(sub, f, k, allow=("colour", "gender", "brand", "budget", "occasion"))
    return phrase, chosen


def b_refine(ctx, cat):
    f = facts(cat, cat.product())
    lq, lchosen = last_query(ctx, f)
    context = {"has_results": True, "last_query": lq, "last_intent": ctx.rng.choice(["new_search", "new_search", "refine"])}
    if ctx.chance(0.15):
        context["focus_product"] = short_title(f["title"])
    b = nice_budget(ctx.rng, f["price"] * ctx.rng.uniform(0.6, 0.9))
    other_colour = ctx.rng.choice([c for c in ["black", "white", "blue", "red", "green", "pink", "grey", "brown"]
                                   if c != f["colour"]])
    brand = f["brand"] or ctx.rng.choice([k for k, v in cat.brands.items() if f["group"] in v[2]] or ["nike"])
    col = colour_word(ctx, other_colour)
    opts = [  # (en, hi, adds, visual, brand_role, budget, reference)
        (f"only {brand}", f"sirf {brand} wale", "brand", False, "made_by_brand", 0, "none"),
        (f"show only {brand} ones", f"bas {brand} ke dikhao", "brand", False, "made_by_brand", 0, "none"),
        (f"any from {brand}?", f"{brand} ka hai kya?", "brand", False, "made_by_brand", 0, "none"),
        (f"no {brand}", f"{brand} nahi chahiye", "brand", False, "made_by_brand", 0, "none"),
        (f"in {col}", f"{col} me dikhao", "colour", True, "no_brand", 0, "none"),
        (f"{col} ones", f"{col} wale", "colour", True, "no_brand", 0, "none"),
        (f"can i get these in {col}?", f"ye {col} me milenge?", "colour", True, "no_brand", 0, "last_results"),
        (f"not {col}", f"{col} nahi", "colour", True, "no_brand", 0, "none"),
        ("cheaper ones", "thoda sasta dikhao", "budget", False, "no_brand", 1, "none"),
        ("something cheaper", "isse sasta kuch", "budget", False, "no_brand", 1, "one_shown_product"),
        ("show these under {b}", "inme se {b} ke andar wale", "budget", False, "no_brand", 2, "last_results"),
        ("under {b}", "{b} ke andar", "budget", False, "no_brand", 2, "none"),
        ("strictly below {b}", "{b} se upar bilkul nahi", "budget", False, "no_brand", 3, "none"),
        ("in cotton", "cotton wale", "material", False, "no_brand", 0, "none"),
        ("without leather", "leather nahi chahiye", "material", False, "no_brand", 0, "none"),
        ("for women instead", "ladies wale dikhao", "gender", False, "no_brand", 0, "none"),
        ("for men", "gents wale", "gender", False, "no_brand", 0, "none"),
        ("in a printed design", "printed wale", "pattern", True, "no_brand", 0, "none"),
        ("any of these in plain?", "inme plain wala hai?", "pattern", True, "no_brand", 0, "last_results"),
        ("with better ratings", "acchi rating wale", "rating", False, "no_brand", 0, "none"),
    ]
    i = ctx.rng.randrange(len(opts))
    en, hi, adds, visual, role, strict, ref = opts[i]
    if ref == "one_shown_product":             # "isse sasta" points at the open product
        context["focus_product"] = short_title(f["title"])
    ctx.ids.append(f"refine:{i}")
    msg = (hi if ctx.lang == "hi" else en).replace("{b}", say_number(ctx, b))
    if adds == "colour" and ref == "none" and ctx.chance(0.15):   # a restatement of the type with a new colour
        msg = f"{col} {type_word(ctx, f['type'])}"
    details = len(set(lchosen) | {adds})
    return msg, context, labels("refine", reference=ref, brand_role=role, visual=visual, budget=strict,
                                spec=1 if details <= 1 else 2), cat_label(f, "gender" in lchosen), f["asin"]


def b_sort(ctx, cat):
    f = facts(cat, cat.product())
    lq, _ = last_query(ctx, f)
    context = {"has_results": True, "last_query": lq, "last_intent": "new_search"}
    en = [("sort by price", "none"), ("price low to high", "none"), ("cheapest first", "none"),
          ("show the cheapest first", "none"), ("highest rated first", "none"), ("sort by rating", "none"),
          ("most popular first", "none"), ("show more", "none"), ("more results", "none"), ("next page", "none"),
          ("load more", "none"), ("sort these by price", "last_results"), ("show me more of these", "last_results"),
          ("can you sort them by rating?", "last_results"), ("expensive ones first", "none"),
          ("put the best rated on top", "none")]
    hi = [("sasta wala pehle", "none"), ("aur dikhao", "none"), ("rating ke hisaab se sort karo", "none"),
          ("aur options dikhao", "none"), ("mehnga wala pehle", "none"), ("inko price ke hisaab se lagao", "last_results"),
          ("sabse sasta upar karo", "none"), ("next page dikhao", "none")]
    msg, ref = ctx.pick("sort", en, hi)
    return msg, context, labels("sort_or_page", reference=ref), None, f["asin"]


def b_similar(ctx, cat):
    f = facts(cat, cat.product())
    lq, _ = last_query(ctx, f)
    shown = {"has_results": True, "last_query": lq, "last_intent": "new_search"}
    t = type_word(ctx, f["type"])
    kind = ctx.rng.choices(["one", "list", "image", "named"], [0.37, 0.15, 0.28, 0.2])[0]
    visual_group = f["group"] in VISUAL
    strict = 0
    if kind == "one":
        o = ordinal(ctx)
        focus = ctx.chance(0.5)
        en = [f"more like the {o} one", f"similar to the {o} one", f"show me products like the {o} one",
              f"anything like the {o} one but cheaper"] + (["show similar", "something like this",
                                                             "more like this one", f"similar {t} to this"] if focus else [])
        hi = [f"{o} wale jaisa aur dikhao", f"{o} jaisa kuch aur"] + (["isse milta julta dikhao", "aise aur dikhao",
                                                                       "iske jaisa aur"] if focus else [])
        msg = ctx.pick("sim_one", en, hi)
        if "cheaper" in msg:
            strict = 1
        context = {**shown, **({"focus_product": short_title(f["title"])} if focus else {})}
        lab = labels("similar_to", reference="one_shown_product", visual=visual_group, budget=strict)
    elif kind == "list":
        msg = ctx.pick("sim_list", ["more like these", "similar ones please", "show me things like these",
                                    "more in this style"], ["aise aur dikhao", "inke jaise aur", "isi type ke aur"])
        lab = labels("similar_to", reference="last_results", visual=visual_group or "style" in msg)
        context = shown
    elif kind == "image":
        c = colour_word(ctx, ctx.rng.choice(["black", "blue", "red", "white"]))
        en = ["find this", "something like this photo", f"{t} like this picture", "do you have this?",
              f"same as in the photo but in {c}", f"find me a {t} like the one in this image", "what is this, show similar"]
        hi = [f"is design ka {t} chahiye", "photo jaisa dikhao", f"ye wala {t} milega?", f"photo jaisa but {c} me"]
        msg = ctx.pick("sim_image", en, hi)
        context = {"has_image": True, **(shown if ctx.chance(0.3) else {})}
        lab = labels("similar_to", reference="uploaded_image", visual=True)
    else:
        if ctx.chance(0.5) and cat.book_titles:
            title = ctx.rng.choice(cat.book_titles)[0].lower()
            msg = ctx.pick("sim_book", [f"books like {title}", f"something similar to {title}",
                                        f"if i liked {title}, what next?"], [f"{title} jaisi books", f"{title} jaisi kitab"])
            group, role = "books", "no_brand"
            explain = "what next" in msg
        else:
            name = ctx.rng.choice(cat.mobile_names).lower() if cat.mobile_names else "oneplus nord"
            msg = ctx.pick("sim_phone", [f"phones like the {name}", f"something similar to {name}",
                                         f"alternatives to {name}"], [f"{name} jaisa phone", f"{name} jaise phone dikhao"])
            group, role, explain = "mobiles", "compared_against", False
        if ctx.chance(0.2):
            bt, strict = budget_text(ctx, ctx.rng.choice([500, 15000, 20000, 30000]) if group == "mobiles" else 500)
            msg += " " + bt
        context = shown if ctx.chance(0.3) else {}
        return msg, context, labels("similar_to", reference="named_product", brand_role=role, explain=explain,
                                    budget=strict), group, None
    if kind != "list" and ctx.chance(0.15):
        bt, strict = budget_text(ctx, nice_budget(ctx.rng, f["price"]))
        msg += " " + bt
        lab["budget_strictness"] = strict
    return msg, context, lab, cat_label(f) if kind == "image" and t in msg else None, f["asin"]


def b_question(ctx, cat):
    f = facts(cat, cat.product())
    lq, _ = last_query(ctx, f)
    shown = {"has_results": True, "last_query": lq, "last_intent": "new_search"}
    use = f["use"] or ctx.rng.choice(USES.get(f["group"], ["daily use"]))
    if ctx.lang == "hi":
        use = re.sub(r"^(the|a|an|my) ", "", use)
    kind = ctx.rng.choices(["one", "list", "named"], [0.65, 0.2, 0.15])[0]
    if kind == "one":
        o = ordinal(ctx)
        focus = ctx.chance(0.6)
        it = "this" if focus else f"the {o} one"
        ith, its = ("ye", "iski") if focus else (f"{o} wala", f"{o} wale ki")
        if ith.startswith(("pehle ", "doosre ", "teesre ")):
            ith = ith.replace("pehle ", "pehla ").replace("doosre ", "doosra ").replace("teesre ", "teesra ")
        en = [(f"is {it} waterproof?", False), (f"does {it} have a warranty?", False), (f"what is {it} made of?", False),
              (f"is {it} good for {use}?", True), (f"how long does the battery last on {it}?", False),
              (f"is {it} worth the price?", True), (f"does {it} come in other colours?", False),
              (f"is {it} original?", False), (f"how many days for delivery of {it}?", False),
              (f"why is {it} so expensive?", True), (f"what size should i take in {it}?", True),
              (f"can {it} be washed in a machine?", False)]
        hi = [(f"kya {ith} washable hai?", False), (f"{its} warranty kitni hai?", False),
              (f"{ith} original hai kya?", False), (f"{ith} {use} ke liye accha hai?", True),
              (f"{ith} lena chahiye kya?", True), (f"{ith} kis material ka hai?", False)]
        msg, explain = ctx.pick("q_one", en, hi)
        context = {**shown, **({"focus_product": short_title(f["title"])} if focus else {})}
        visual = "colours" in msg
        return msg, context, labels("product_question", reference="one_shown_product", visual=visual,
                                    explain=explain), None, f["asin"]
    if kind == "list":
        en = [("are any of these waterproof?", False), ("do these come with a warranty?", False),
              ("are these all cotton?", False), ("do all of these have free delivery?", False),
              ("are these good quality?", True)]
        hi = [("inme se koi waterproof hai?", False), ("ye sab original hai?", False), ("inki quality kaisi hai?", True)]
        msg, explain = ctx.pick("q_list", en, hi)
        return msg, shown, labels("product_question", reference="last_results", explain=explain), None, f["asin"]
    if ctx.chance(0.5) and cat.mobile_names:
        name = ctx.rng.choice(cat.mobile_names).lower()
        msg, explain = ctx.pick("q_named_phone", [(f"does the {name} support fast charging?", False),
                                                  (f"is {name} good for gaming?", True),
                                                  (f"what is the battery of {name}?", False),
                                                  (f"is {name} worth buying in 2026?", True)],
                                [(f"{name} me 5g hai?", False), (f"{name} lena chahiye kya?", True)])
        return msg, {}, labels("product_question", reference="named_product", brand_role="made_by_brand",
                               explain=explain), "mobiles", None
    title = ctx.rng.choice(cat.book_titles)[0].lower()
    msg, explain = ctx.pick("q_named_book", [(f"is {title} worth reading?", True), (f"how many pages is {title}?", False),
                                             (f"is {title} available in hindi?", False)],
                            [(f"{title} padhne layak hai?", True), (f"{title} hindi me milegi?", False)])
    return msg, {}, labels("product_question", reference="named_product", explain=explain), "books", None


def b_compare(ctx, cat):
    f = facts(cat, cat.product())
    lq, _ = last_query(ctx, f)
    shown = {"has_results": True, "last_query": lq, "last_intent": "new_search"}
    use = f["use"] or ctx.rng.choice(USES.get(f["group"], ["daily use"]))
    if ctx.lang == "hi":
        use = re.sub(r"^(the|a|an|my) ", "", use)
    kind = ctx.rng.choices(["list", "named", "brands"], [0.65, 0.2, 0.15])[0]
    if kind == "list":
        o1, o2 = ctx.rng.sample(["first", "second", "third", "fourth", "last"], 2)
        en = ["compare the first two", f"compare the {o1} and {o2}", f"which is better, the {o1} or the {o2}?",
              f"{o1} vs {o2}", f"which of these is best for {use}?", "which one should i pick?",
              f"what's the difference between the {o1} and {o2} one?", "compare all of these"]
        hi = ["pehla ya doosra, kaunsa better hai?", "inme se sabse accha kaunsa hai?", f"{use} ke liye inme se kaunsa lu?",
              "pehle teen compare karo", "doosra aur teesra me kya fark hai?"]
        msg = ctx.pick("cmp_list", en, hi)
        return msg, shown, labels("compare", reference="last_results", explain=True), None, f["asin"]
    if kind == "named" and len(cat.mobile_names) > 2:
        a, b = (n.lower() for n in ctx.rng.sample(cat.mobile_names, 2))
        msg = ctx.pick("cmp_named", [f"{a} vs {b}", f"compare {a} and {b}", f"which is better: {a} or {b}?"],
                       [f"{a} ya {b}, kaunsa lu?", f"{a} aur {b} me kaunsa better hai?"])
        return msg, {}, labels("compare", reference="named_product", brand_role="made_by_brand", explain=True), \
            "mobiles", None
    peers = [k for k, v in cat.brands.items() if f["group"] in v[2] and v[1] >= 60]
    if len(peers) < 2:
        peers = ["boat", "jbl"]
        f = {**f, "type": "earbuds", "group": "audio", "share": 1.0}
    a, b = ctx.rng.sample(peers, 2)
    t = type_word(ctx, f["type"])
    msg = ctx.pick("cmp_brands", [f"{a} vs {b} {t}", f"{t}: {a} or {b}?", f"is {a} better than {b} for {t}?"],
                   [f"{a} ya {b}, kiska {t} accha hai?", f"{t} ke liye {a} better hai ya {b}?"])
    return msg, {}, labels("compare", brand_role="made_by_brand", explain=True), cat_label(f), f["asin"]


CHITCHAT = (["hi", "hello", "hey there", "thanks", "thank you so much", "who are you?", "how are you?", "ok",
             "great, thanks", "bye", "good morning", "you are helpful", "cool", "what can you do?", "nice", "hey",
             "hii", "good evening", "thanks a lot", "that's all", "awesome", "perfect", "lol", "hmm",
             "are you a bot?", "what's your name?", "nice to meet you", "see you", "thanks, that helps", "ok cool",
             "got it", "sounds good", "good night", "who made you?", "you're smart", "wow"],
            ["namaste", "shukriya", "theek hai", "dhanyavaad", "kaise ho?", "accha", "badhiya", "chalo bye",
             "tum kaun ho?", "kya kar sakte ho?", "haan", "hmm theek", "thik hai bhai", "kya haal hai?",
             "bahut badhiya", "thanks yaar", "achha laga", "aur batao", "tumhara naam kya hai?", "ok ji",
             "chalo theek hai", "mast"])
OOS = (["write my essay on pollution", "what's the weather today?", "solve this maths problem: 23 x 17",
        "who won the match yesterday?", "book a flight to delhi", "write code for bubble sort", "tell me a joke",
        "translate this to french", "what is the capital of australia?", "help me with my homework",
        "write a poem about rain", "what is the latest news?", "how do i file my taxes?", "recommend a movie",
        "what time is it?", "set an alarm for 6am", "who is the prime minister of india?", "what's 15% of 2400?",
        "explain quantum physics", "write an email to my boss", "how to lose weight fast?", "book a cab",
        "play some music", "what is the bitcoin price?", "summarise this article", "how do i fix my wifi?",
        "write a cover letter", "which movie releases this friday?", "give me a recipe for paneer butter masala",
        "how to apply for a passport?", "is it going to rain tomorrow?", "plan my trip to goa"],
       ["mera essay likh do", "aaj mausam kaisa hai?", "cricket score kya hai?", "ek joke sunao",
        "homework me help karo", "delhi ki train kab hai?", "koi movie batao", "gaana bajao", "alarm laga do",
        "paneer ki recipe batao", "passport kaise banwaye?", "goa trip plan karo", "mera resume likh do",
        "bitcoin ka rate kya hai?", "kal baarish hogi kya?", "is sawal ka answer batao"])


def b_chitchat(ctx, cat):
    msg = ctx.pick("chitchat", *CHITCHAT)
    return msg, chat_context(ctx, cat), labels("chitchat"), "unclear", None


def chat_context(ctx, cat):
    """Small talk lands anywhere in a conversation: nothing on screen, results, or an open product."""
    r = ctx.rng.random()
    if r < 0.4:
        return {}
    f = facts(cat, cat.product())
    lq, _ = last_query(ctx, f)
    context = {"has_results": True, "last_query": lq, "last_intent": ctx.rng.choice(["new_search", "refine",
                                                                                     "product_question"])}
    if r > 0.8:
        context["focus_product"] = short_title(f["title"])
    return context


def b_oos(ctx, cat):
    msg = ctx.pick("oos", *OOS)
    return msg, chat_context(ctx, cat), labels("out_of_scope"), "unclear", None


BUILDERS = {"ns_detail": b_ns_detail, "ns_explain": b_ns_explain, "ns_vague": b_ns_vague, "ns_exact": b_ns_exact,
            "ns_logo": b_ns_logo, "ns_compared": b_ns_compared, "refine": b_refine, "sort": b_sort,
            "similar": b_similar, "question": b_question, "compare": b_compare, "chitchat": b_chitchat, "oos": b_oos}

# ---------------------------------------------------------------- assembly


def unit(s: str) -> float:
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


SHARED_FAMILIES = ("budget", "gender", "ord", "wrap")


def main_family(ids):
    """The phrase that carries the row's decision; shared slot phrases (budget, gender, ordinal) only when
    nothing else was picked, so holding a family out holds out a way of asking, not a way of saying ₹3,000."""
    own = [i for i in ids if not i.startswith(SHARED_FAMILIES)]
    return (own or [i for i in ids if i.startswith("wrap")] or ids or [None])[0]


def make_row(name, ctx, cat, profile, rng):
    msg, context, lab, group, asin = BUILDERS[name](ctx, cat)
    msg = noise(ctx, msg)
    p = parse(msg, profile)
    state = st.build(msg, p, context)
    expected = dict(lab)
    cat_found = bool(p.type or p.group)
    if group and (not cat_found or rng.random() < 0.3):
        expected["category_l1"] = group
    qs = pack(cat_found)                       # as at run time; a question without a label is not trained on
    if "category_l1" in expected:
        qs = {**qs, "category_l1": QUESTIONS["category_l1"]}
    expected = {k: v for k, v in expected.items() if k in qs}
    tid = f"{name}|{main_family(ctx.ids) or name}"
    return {"state": state, "questions": qs, "expected": expected, "tid": tid, "lang": ctx.lang,
            "intent": lab["intent"], "builder": name, "asin": asin, "parser_group": p.group}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=4400)
    ap.add_argument("--seed", type=int, default=52)
    ap.add_argument("--profile", default="full")
    ap.add_argument("--out", default=str(ROOT / "data/laya"))
    a = ap.parse_args()
    rng = random.Random(a.seed)
    cat = Catalog(a.profile, rng)
    names, w = zip(*WEIGHTS.items())
    rows, seen = [], set()
    tries = 0
    while len(rows) < a.rows and tries < a.rows * 5:
        tries += 1
        name = rng.choices(names, w)[0]
        ctx = Ctx(rng, "hi" if rng.random() < HINGLISH_SHARE else "en")
        row = make_row(name, ctx, cat, a.profile, rng)
        key = json.dumps(row["state"], sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        rows.append(row)
    for i, r in enumerate(rows):
        r["id"] = f"l52-{i:05d}"
        if unit("tid:" + r["tid"]) < UNSEEN_SHARE:
            r["split"] = "dev_unseen"
        else:
            u = unit("p:" + (r["asin"] or r["state"]["message"]))
            r["split"] = "train" if u < 0.85 else "calib" if u < 0.93 else "dev"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    order = ["id", "split", "builder", "tid", "lang", "intent", "asin", "parser_group", "state", "questions", "expected"]
    for split in ("train", "calib", "dev", "dev_unseen"):
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as fh:
            for r in rows:
                if r["split"] == split:
                    fh.write(json.dumps({k: r[k] for k in order}, ensure_ascii=False) + "\n")
    srng = random.Random(a.seed + 1)
    by = {}
    for r in rows:
        by.setdefault((r["intent"], r["lang"]), []).append(r)
    sample = []
    for k in sorted(by):
        sample += srng.sample(by[k], min(len(by[k]), max(4, round(300 * len(by[k]) / len(rows)))))
    with open(out / "check_sample.jsonl", "w", encoding="utf-8") as fh:
        for r in sample[:300]:
            fh.write(json.dumps({"id": r["id"], "state": r["state"], "expected": r["expected"]}, ensure_ascii=False) + "\n")
    report = summarise(rows)
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("rows", "decisions", "splits", "intent_share", "state_tokens_est")},
                     indent=1))


def summarise(rows):
    dec = Counter()
    per_q = {}
    for r in rows:
        for q, v in r["expected"].items():
            dec[q] += 1
            per_q.setdefault(q, Counter())[str(v)] += 1
    n = len(rows)
    toks = sorted(len(json.dumps(r["state"], ensure_ascii=False)) / 3.6 for r in rows)
    return {
        "rows": n, "decisions": sum(dec.values()), "decisions_per_question": dict(dec),
        "splits": dict(Counter(r["split"] for r in rows)),
        "lang": dict(Counter(r["lang"] for r in rows)),
        "intent_share": {k: round(v / n, 3) for k, v in Counter(r["intent"] for r in rows).most_common()},
        "labels": {q: dict(c.most_common()) for q, c in per_q.items()},
        "phrase_families": len({r["tid"] for r in rows}),
        "parser_found_category": round(sum(bool(r["parser_group"]) for r in rows) / n, 3),
        "state_tokens_est": {"median": round(toks[n // 2]), "p95": round(toks[int(n * 0.95)]), "max": round(toks[-1])},
    }


if __name__ == "__main__":
    main()
