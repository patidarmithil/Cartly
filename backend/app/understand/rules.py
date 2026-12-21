"""Rule parser (Phase 5, step 5.1; docs/05-laya-decision-layer.md, "What the rule parser extracts").

Exact extraction from one message, in a few milliseconds, before Laya runs: category, budget, brand, colour,
gender, sizes and specs, pack and quantity, book and digital slots, fits, age, negation, sort and paging words,
and the off-topic and medical checks. English and common Hinglish ("neela kurta 500 tak", "sasta wala dikhao").

    from backend.app.understand.rules import parse
    p = parse("black running shoes for men under 3k")
    p.group, p.price_max, p.colours, p.gender      # "footwear", 3000.0, ["black"], "men"

How it reads a message: normalise to tokens (text.py), then claim tokens in a fixed order, each step looking up
phrases in the lexicon (lexicon.py) among the tokens no earlier step took:

  1. phone models ("iphone 15", "galaxy s23"), specs and numbers with units ("8 gb", "5 kg", "pack of 3")
  2. budgets that say so (a currency, "under", "ke andar", a range)
  3. category words. The group is resolved here, because it decides what the rest means: "500" is a budget for
     shoes and a face value for a gift card; "kg" is pack weight for rice and equipment weight for dumbbells.
     With two category words the later one is the product ("iphone 15 cover", "laptop backpack"), unless it
     follows "for" or comes before "ke liye"
  4. a bare number that is a plausible price for that group ("shoes 2000"), flagged as a guess
  5. values: diet, sort words, features, occasion, pattern, material, size, book and digital slots, colour
  6. authors and brands, then how each brand is meant ("like nike" compares, "nike design" is a print)
  7. negation: a cue in front of or after a found value ("not leather", "leather nahi") moves it to exclude
  8. the search text: what is left, with Hinglish values replaced by their English canonical form and the
     budget, filler, sort words and excluded values removed

Nothing here judges intent or reference; that is Laya's job. The parse is also Laya's `found` state.
"""

import re
import sys
import time
from typing import Any

from pydantic import BaseModel, Field

from backend.app.understand import lexicon as lx
from backend.app.understand.text import normalize

# groups where a colour, pattern or occasion is a property of the product
COLOUR_GROUPS_NO = {"books", "grocery", "digital"}
LOOK_GROUPS = {"womens_clothing", "mens_clothing", "footwear", "bags_watches_accessories", "jewellery",
               "home_kitchen", "sports", "toys_baby"}
DEVICE_TYPES = {"smartphone", "laptop", "desktop", "tablet", "tv", "smartwatch", "camera", "monitor"}
SCREEN_WORDS = {"tv", "tvs", "television", "monitor", "camera", "display", "screen", "uhd", "projector", "led",
                "oled", "qled", "smart", "resolution"}
# words after which a category word names a part or a target, not the product ("cover with a ring holder")
FOR_CUES = {"for", "compatible with", "compatible for", "fits", "fit for", "suitable for", "with", "includes",
            "including", "that", "which", "plus", "has", "having", "featuring", "to protect", "from", "by", "like"}
POST_FOR = {"ke liye", "keliye", "ka", "ki", "ke", "wala", "wali", "wale", "ko"}
REL_BEFORE = {"for", "my", "mere", "meri", "mera", "apne", "apni", "to", "gift for", "for my"}
REL_AFTER = {"ke liye", "keliye", "ko", "ka", "ki", "ke", "liye"}
BY_CUES = {"by", "written by", "author", "likhi", "ki likhi"}
# makers of devices: named in an accessory query they are usually what it fits, not who made it
DEVICE_MAKERS = {"apple", "samsung", "oneplus", "realme", "redmi", "xiaomi", "mi", "vivo", "oppo", "iqoo", "poco",
                 "google", "motorola", "nokia", "nothing", "dell", "hp", "lenovo", "asus", "acer", "msi", "canon",
                 "nikon", "sony", "fujifilm", "gopro", "dji", "ifb", "lg", "whirlpool", "bosch", "haier", "panasonic",
                 "honda", "hyundai", "maruti", "tata", "mahindra", "royal enfield", "hero", "tvs", "bajaj", "yamaha",
                 "ktm", "suzuki", "toyota", "kia", "amazfit", "fitbit", "garmin", "playstation", "xbox", "microsoft",
                 "infinix", "tecno", "honor", "huawei"}
FIT_CUES = {"for", "fits", "fit", "compatible with", "compatible for", "suitable for", "works with", "protect my",
            "to protect", "of my", "for my"}
PRICE_NEXT_OK = {"rs", "rupees", "rupaye", "only", "ka", "ki", "ke", "wala", "wali", "wale", "waala", "mein", "me",
                 "budget", "max", "tak", "range", "approx", "around", "se", "dikhao", "chahiye", "please", "pls"}
GROUP_COVER = 0.95
PURITY = {"14k", "18k", "22k", "24k", "9k"}
WEAK_CUES = {"in", "max", "maximum", "from", "min", "minimum", "over", "starting", "starting from", "budget"}
# a type with one of these words is an accessory: a device maker named next to it is usually what it fits
ACCESSORY_WORDS = {"cover", "case", "guard", "glass", "protector", "charger", "cable", "adapter", "strap", "skin",
                   "holder", "mount", "stand", "pouch", "earpads", "filter", "lights", "light", "bag", "sleeve",
                   "remote", "battery", "lens", "tripod", "keyboard", "mouse", "stylus", "dock", "hub", "mat"}
MAKER_CUES = {"from", "by", "brand", "of brand", "company", "ka", "ki", "ke"}
SPEC_NOUNS = {"ram", "battery", "camera", "storage", "screen", "display", "processor", "memory", "ssd", "lens",
              "charger", "charging", "speaker", "mic", "microphone", "jar", "jars", "remote"}
HINGLISH_GENDER = {"purush", "mard", "mardon", "aadmi", "aurat", "auraton", "mahila", "mahilaon", "bachche", "bacche",
                   "bachcha", "baccha", "bachon", "bacchon", "bachchon"}
NAME_STOP = {"but", "and", "or", "with", "under", "below", "for", "in", "from", "se", "ke", "tak", "jaisa", "jaisi",
             "jaise", "par", "lekin", "cheaper", "better", "sasta", "same"}
DEICTIC = {"this", "these", "that", "those", "it", "them", "one", "ye", "yeh", "is", "isse", "iske", "inke", "photo",
           "picture", "image"}
NUM = re.compile(r"^\d+(?:\.\d+)?$")
NUM_K = re.compile(r"^(\d+(?:\.\d+)?)k$")
YEARISH = range(1950, 2036)
BLOCK_PREV = {"class", "std", "standard", "size", "uk", "us", "eu", "spf", "no", "number", "model", "series",
              "version", "gen", "top", "edition", "part", "vol", "volume", "chapter", "level", "grade", "iphone",
              "note", "galaxy", "pixel", "nord", "rtx", "gtx", "ryzen", "core", "windows", "office", "ps", "xbox",
              "redmi", "oneplus", "of", "page", "pages", "year", "age", "track", "season", "episode", "pro", "max",
              "ultra", "plus", "mini", "lite", "airdopes", "rockerz", "buds", "watch", "series", "ipad", "apple"}

UNITS = {  # unit token -> (kind, multiplier)
    "gb": ("gb", 1), "tb": ("gb", 1024), "mah": ("mah", 1), "mp": ("mp", 1),
    "inch": ("inch", 1), "inches": ("inch", 1), "cm": ("cm", 1), "mm": ("mm", 1),
    "kg": ("kg", 1), "kgs": ("kg", 1), "g": ("g", 1), "gm": ("g", 1), "gms": ("g", 1), "gram": ("g", 1),
    "grams": ("g", 1), "ml": ("ml", 1), "l": ("l", 1), "ltr": ("l", 1), "litre": ("l", 1), "litres": ("l", 1),
    "liter": ("l", 1), "liters": ("l", 1), "w": ("w", 1), "watt": ("w", 1), "watts": ("w", 1),
    "hours": ("hours", 1), "hour": ("hours", 1), "hrs": ("hours", 1), "hr": ("hours", 1),
    "pages": ("pages", 1), "page": ("pages", 1), "year": ("year", 1), "years": ("year", 1), "yr": ("year", 1),
    "yrs": ("year", 1), "saal": ("year", 1), "sal": ("year", 1), "month": ("month", 1), "months": ("month", 1),
    "pack": ("count", 1), "packs": ("count", 1), "pcs": ("count", 1), "pc": ("count", 1), "pieces": ("count", 1),
    "piece": ("count", 1), "pairs": ("pairs", 1), "pair": ("pairs", 1), "devices": ("devices", 1),
    "device": ("devices", 1), "users": ("devices", 1), "user": ("devices", 1), "seater": ("seater", 1),
    "star": ("star", 1), "jar": ("jars", 1), "jars": ("jars", 1), "burner": ("burners", 1), "burners": ("burners", 1),
    "m": ("m", 1), "meter": ("m", 1), "metre": ("m", 1), "meters": ("m", 1), "metres": ("m", 1), "mtr": ("m", 1),
    "ft": ("ft", 1), "feet": ("ft", 1), "hz": ("hz", 1),
}
PHONE = re.compile(
    r"(?<!\S)(iphone|ipad|samsung galaxy|galaxy|samsung|redmi note|redmi|xiaomi|poco|oneplus nord|oneplus|nord|"
    r"google pixel|pixel|vivo|oppo|realme narzo|realme|narzo|iqoo|moto|motorola|nothing phone|infinix|tecno|lava|"
    r"nokia|honor)\s((?:(?:ce|gt|note|edge|neo|c|x|f|m|a|y|v|t|k|z|s)\s)?[a-z]{0,2}\d{1,3}[a-z]{0,3}"
    r"(?:\s(?:pro\+?|max|plus|ultra|lite|mini|prime|neo|fe|5g|4g|power|turbo|play|edge|fusion|se|e|s|t|r))*)(?!\S)")
PHONE_BRAND = {"iphone": "apple", "ipad": "apple", "samsung": "samsung", "galaxy": "samsung", "redmi": "redmi",
               "xiaomi": "xiaomi", "poco": "poco", "oneplus": "oneplus", "nord": "oneplus", "google": "google",
               "pixel": "google", "vivo": "vivo", "oppo": "oppo", "realme": "realme", "narzo": "realme",
               "iqoo": "iqoo", "moto": "motorola", "motorola": "motorola", "nothing": "nothing",
               "infinix": "infinix", "tecno": "tecno", "lava": "lava", "nokia": "nokia", "honor": "honor"}
SPECS = [  # (slot, regex on the normalised text); group 1 (and 2) hold the value
    ("pack_count", re.compile(r"(?<!\S)(?:pack|set|combo|box|bundle) of (\d{1,3})(?!\S)")),
    ("size", re.compile(r"(?<!\S)(?:size|uk|ind|india|euro|eu) (\d{1,2}(?:\.5)?)(?!\S)")),
    ("size", re.compile(r"(?<!\S)size (xxs|xs|s|m|l|xl|xxl|xxxl|\dxl|free size)(?!\S)")),
    ("waist", re.compile(r"(?<!\S)(?:(\d{2}) waist|waist (\d{2}))(?!\S)")),
    ("class", re.compile(r"(?<!\S)(?:class (\d{1,2})|(\d{1,2}) (?:th|st|nd|rd) (?:class|std|standard)|std (\d{1,2}))(?!\S)")),
    ("spf", re.compile(r"(?<!\S)spf (\d{2,3})\+?(?!\S)")),
    ("ram_storage", re.compile(r"(?<!\S)(\d{1,2}) / (\d{2,4})(?: gb)?(?!\S)")),
    ("cpu_gen", re.compile(r"(?<!\S)(\d{1,2}) (?:th|st|nd|rd) gen(?:eration)?(?!\S)")),
    ("processor", re.compile(r"(?<!\S)((?:intel )?core (?:i[3579]|ultra [579])|i[3579]|ryzen [3579](?: \d{4}[a-z]{0,2})?|"
                             r"(?:apple )?m[1-4](?: pro| max)?(?= chip| macbook| laptop|$)|celeron|pentium|"
                             r"snapdragon(?: \d{3,4}| 8 gen \d)?|dimensity \d{3,4}|helio [a-z]?\d{2,3})(?!\S)")),
    ("gpu", re.compile(r"(?<!\S)((?:nvidia )?(?:geforce )?(?:rtx|gtx) ?\d{4}(?: ti)?)(?!\S)")),
]


class RuleParse(BaseModel):
    text: str
    norm: str = ""
    group: str | None = None                 # the profile key, also the category_l1 filter
    groups: list[str] = Field(default_factory=list)   # all groups the category word may mean, best first
    group_conf: float = 0.0                  # share of catalog products of that type in `group`
    group_hint: str | None = None            # a group implied without a category word (brand, author, model)
    type: str | None = None                  # canonical product type of the head noun
    category_words: list[str] = Field(default_factory=list)
    price_min: float | None = None
    price_max: float | None = None
    price_guess: bool = False                # budget read from a bare number: show it as a removable chip
    brands: list[str] = Field(default_factory=list)          # brand_key values of makers
    brands_soft: list[str] = Field(default_factory=list)     # weak or off-group brands: boost only
    brands_compared: list[str] = Field(default_factory=list) # "like nike", "nike jaisa"
    logo_brands: list[str] = Field(default_factory=list)     # "nike design", "nike logo"
    authors: list[str] = Field(default_factory=list)
    colours: list[str] = Field(default_factory=list)         # catalog shades
    colour_families: list[str] = Field(default_factory=list)
    gender: str | None = None
    patterns: list[str] = Field(default_factory=list)
    materials: list[str] = Field(default_factory=list)
    occasions: list[str] = Field(default_factory=list)
    diet: list[str] = Field(default_factory=list)
    slots: dict[str, Any] = Field(default_factory=dict)      # specs and group slots, see SLOT_NAMES in planner
    exclude: dict[str, list[str]] = Field(default_factory=dict)
    sort: str | None = None
    command: str | None = None               # "more" or "reset"
    command_only: bool = False               # the whole message is a command: Laya can be skipped
    off_topic: bool = False
    medical: bool = False
    gift: bool = False
    named_product: str | None = None         # "books like atomic habits" -> "atomic habits"
    known_item: bool = False                 # short, names a model, brand or author and little else
    keywords: list[str] = Field(default_factory=list)        # leftover words no rule explained
    search_text: str = ""
    spans: list[tuple[str, str, str]] = Field(default_factory=list)  # (label, words, value), for debugging
    ms: float = 0.0

    def found(self) -> dict:
        """The short `found` dict of the Laya state (docs/05, "The state Laya reads")."""
        f = {"category": self.type or self.group, "group": self.group, "brand": self.brands or self.brands_soft
             or self.brands_compared or self.logo_brands, "colour": self.colours, "gender": self.gender,
             "price_max": self.price_max, "price_min": self.price_min, "exclude": self.exclude,
             "sort": self.sort, "named_product": self.named_product}
        return {k: v for k, v in f.items() if v not in (None, [], {}, "")}


class _State:
    """Tokens of one message and which step claimed each."""

    def __init__(self, norm: str):
        self.toks = norm.split()
        self.n = len(self.toks)
        self.owner: list[str | None] = [None] * self.n
        self.hits: list[dict] = []      # every value found: label, i, j, field, value, emit
        starts, pos = [], 0
        for t in self.toks:
            starts.append(pos)
            pos += len(t) + 1
        self.starts = starts

    def free(self, i: int, j: int) -> bool:
        return 0 <= i < j <= self.n and all(o is None for o in self.owner[i:j])

    def claim(self, i: int, j: int, label: str) -> None:
        for k in range(i, j):
            self.owner[k] = label

    def words(self, i: int, j: int) -> str:
        return " ".join(self.toks[i:j])

    def at(self, table: lx.Table, i: int, need_free: bool = True) -> tuple[int, Any] | None:
        """Longest phrase of `table` starting at token i: (end, value)."""
        for n in range(min(table.maxn, self.n - i), 0, -1):
            if need_free and not self.free(i, i + n):
                continue
            v = table.get(self.words(i, i + n))
            if v is not None:
                return i + n, v
        return None

    def ending(self, table: lx.Table, j: int, need_free: bool = False) -> tuple[int, Any] | None:
        """Longest phrase of `table` ending just before token j: (start, value)."""
        for n in range(min(table.maxn, j), 0, -1):
            if need_free and not self.free(j - n, j):
                continue
            v = table.get(self.words(j - n, j))
            if v is not None:
                return j - n, v
        return None

    def scan(self, table: lx.Table, need_free: bool = True) -> list[tuple[int, int, Any]]:
        out, i = [], 0
        while i < self.n:
            m = self.at(table, i, need_free)
            if m:
                out.append((i, m[0], m[1]))
                i = m[0]
            else:
                i += 1
        return out

    def tok_span(self, a: int, b: int) -> tuple[int, int]:
        """Character span of the normalised text -> token span."""
        i = next(k for k, s in enumerate(self.starts) if s >= a)
        j = max(k for k, s in enumerate(self.starts) if s < b) + 1
        return i, j

    def hit(self, label: str, i: int, j: int, field: str, value, emit: str | None = None) -> dict:
        h = {"label": label, "i": i, "j": j, "field": field, "value": value,
             "emit": self.words(i, j) if emit is None else emit}
        self.hits.append(h)
        self.claim(i, j, label)
        return h


def _num_at(s: _State, i: int) -> tuple[float, int] | None:
    """A number starting at token i, with a "k" / "hazar" / "lakh" multiplier: (value, end)."""
    if i >= s.n:
        return None
    t = s.toks[i]
    m = NUM_K.match(t)
    if m:
        return float(m.group(1)) * 1000, i + 1
    if not NUM.match(t):
        return None
    v, j = float(t), i + 1
    if j < s.n and s.toks[j] in s_lex().multipliers:
        v, j = v * s_lex().multipliers[s.toks[j]], j + 1
    return v, j


_LEX: lx.Lexicon | None = None


def s_lex() -> lx.Lexicon:
    global _LEX
    if _LEX is None:
        _LEX = lx.load()
    return _LEX


def _op_before(s: _State, i: int, lex: lx.Lexicon) -> str | None:
    for table, op in ((lex.price_max_before, "max"), (lex.price_min_before, "min"), (lex.price_around_before, "around")):
        if s.ending(table, i):
            return op
    return None


def _op_after(s: _State, j: int, lex: lx.Lexicon) -> tuple[str, int] | None:
    for table, op in ((lex.price_max_after, "max"), (lex.price_min_after, "min"), (lex.price_around_after, "around")):
        m = s.at(table, j, need_free=False)
        if m:
            return op, m[0]
    if j < s.n and s.toks[j] == "+":
        return "min", j + 1
    return None


# ---------------------------------------------------------------- steps

def _flags(s: _State, p: RuleParse, lex: lx.Lexicon) -> None:
    p.off_topic = bool(s.scan(lex.off_topic, need_free=False))
    p.medical = bool(s.scan(lex.medical, need_free=False))
    p.gift = bool(s.scan(lex.gift_cues, need_free=False))


def _phone_models(s: _State, p: RuleParse, norm: str, lex: lx.Lexicon) -> list[dict]:
    out = []
    for m in PHONE.finditer(norm):
        i, j = s.tok_span(m.start(), m.end())
        if not s.free(i, j):
            continue
        if j < s.n and s.toks[j] in lex.not_price_units:      # "samsung 55 inch" is a size, not a model
            continue
        if m.group(1) == "samsung" and not re.match(r"[a-z]", m.group(2)):
            continue
        model = s.words(i, j)
        h = s.hit("model", i, j, "fits_model", model)
        brand = PHONE_BRAND.get(m.group(1).split()[0])
        if brand and brand in lex.brands:
            h["brand"] = lex.brands.get(brand)[0]
        out.append(h)
    return out


def _specs(s: _State, p: RuleParse, norm: str) -> list[dict]:
    out = []
    for slot, rx in SPECS:
        for m in rx.finditer(norm):
            i, j = s.tok_span(m.start(), m.end())
            if not s.free(i, j):
                continue
            vals = [g for g in m.groups() if g]
            if slot == "ram_storage":
                out.append(s.hit("spec", i, j, "ram_gb", int(vals[0])))
                out[-1]["storage_gb"] = int(vals[1])
                continue
            v = vals[0]
            out.append(s.hit("spec", i, j, slot, int(v) if v.isdigit() else v))
    return out


def _units(s: _State, lex: lx.Lexicon) -> list[dict]:
    """Numbers followed by a unit word: raw mentions, named later once the group is known."""
    out = []
    for i in range(s.n - 1):
        if not s.free(i, i + 2) or not NUM.match(s.toks[i]):
            continue
        u = UNITS.get(s.toks[i + 1])
        if not u and s.toks[i + 1] in ("ssd", "hdd", "emmc", "rom") and s.toks[i] in ("128", "256", "512", "1", "2"):
            mult = 1024 if s.toks[i] in ("1", "2") else 1
            s.hits.append({"label": "unit", "i": i, "j": i + 2, "field": "gb", "value": float(s.toks[i]) * mult,
                           "op": "eq", "emit": s.words(i, i + 2), "nxt": s.toks[i + 1]})
            s.claim(i, i + 2, "unit")
            out.append(s.hits[-1])
            continue
        if not u:
            continue
        kind, mult = u
        j = i + 2
        if kind == "year" and j < s.n and s.toks[j] in ("old", "ka", "ki", "ke"):
            kind, j = "age", j + 1
        op = _op_before(s, i, lex)
        after = _op_after(s, j, lex)
        if after:
            op = after[0]
        h = {"label": "unit", "i": i, "j": j, "field": kind, "value": float(s.toks[i]) * mult, "op": op or "eq",
             "emit": s.words(i, j)}
        # "3 - 5 years": the first number shares the unit
        if i >= 2 and s.toks[i - 1] in ("-", "to") and NUM.match(s.toks[i - 2]) and s.free(i - 2, i):
            h["low"] = float(s.toks[i - 2])
            h["i"] = i - 2
        s.hits.append(h)
        s.claim(h["i"], j, "unit")
        out.append(h)
    return out


def _resolutions(s: _State, lex: lx.Lexicon) -> None:
    screen = any(t in SCREEN_WORDS for t in s.toks)
    for i, j, v in s.scan(lex.resolutions):
        if s.words(i, j) in ("4k", "8k", "hd") and not screen:
            continue
        s.hit("spec", i, j, "resolution", v)


def _prices(s: _State, p: RuleParse, lex: lx.Lexicon) -> list[tuple[float, int, int]]:
    """Budgets that say they are budgets. Returns the bare numbers left for the group-aware pass."""
    nums, i = [], 0
    while i < s.n:
        if s.free(i, i + 1):
            m = _num_at(s, i)
            if m and (m[1] >= s.n or s.toks[m[1]] not in lex.not_price_units or s.toks[m[1]] in lex.multipliers):
                nums.append((m[0], i, m[1]))
                i = m[1]
                continue
        i += 1

    def currency_before(k: int) -> int | None:
        e = s.ending(lex.currency, k)
        return e[0] if e else None

    def currency_after(k: int) -> int | None:
        m = s.at(lex.currency, k, need_free=False)
        return m[0] if m else None

    used, bare = set(), []
    # ranges: "between 2000 and 5000", "2000 - 5000", "2k to 4k", "2000 se 5000 tak"
    for a, b in zip(nums, nums[1:]):
        v1, i1, j1 = a
        v2, i2, j2 = b
        if i2 != j1 + 1 or s.toks[j1] not in ("-", "to", "and", "se", "or") or not v2 > v1:
            if not (i2 == j1 + 2 and s.toks[j1] in lex.currency and s.toks[j1 + 1] in ("-", "to", "and", "se")):
                continue
        start = currency_before(i1) if currency_before(i1) is not None else i1
        ctx = s.ending(lex.price_min_before, start) or s.ending(lex.price_max_before, start) or \
            (start > 0 and s.toks[start - 1] in ("between", "range", "beech", "bich")) or start != i1 or \
            currency_after(j2) is not None or currency_before(i2) is not None
        end = currency_after(j2) or j2
        tail = s.at(lex.price_max_after, end, need_free=False)
        if tail or (end < s.n and s.toks[end] in ("ke", "range")):
            ctx = True
            end = tail[0] if tail else end
            if end < s.n and s.toks[end] in ("beech", "bich", "range"):
                end += 1
        if not ctx and not (v1 >= 100 and v2 <= v1 * 20 and int(v1) not in YEARISH and int(v2) not in YEARISH
                            and s.toks[j1] in ("-", "to")):
            continue                        # "kurti 500 to 800": two plain amounts joined by "to" are a range
        if start > 0 and s.toks[start - 1] in ("between", "from", "range", "budget"):
            start -= 1
        p.price_min, p.price_max = v1, v2
        s.claim(start, end, "price")
        s.hits.append({"label": "price", "i": start, "j": end, "field": "price", "value": [v1, v2], "emit": ""})
        used |= {i1, i2}
    for v, i, j in nums:
        if i in used:
            continue
        start = currency_before(i)
        has_cur = start is not None
        start = i if start is None else start
        end = currency_after(j)
        has_cur = has_cur or end is not None
        end = j if end is None else end
        op = _op_before(s, start, lex)
        b = None
        if op:
            for table in (lex.price_max_before, lex.price_min_before, lex.price_around_before):
                e = s.ending(table, start)
                if e:
                    b = e[0]
                    break
        after = _op_after(s, end, lex)
        if after:
            op, end = after
        if not op and not has_cur:
            bare.append((v, i, j))
            continue
        # "in 2004", "air max 90", "from 2019": weak cue words need a plausible, non-year amount
        weak = b is not None and not after and s.words(b, start) in WEAK_CUES
        if not has_cur and (v < 20 or s.toks[i] in PURITY or
                            (weak and (v < 100 or (int(v) in YEARISH and v == int(v))))):
            continue
        start = b if b is not None else start
        if op == "min":
            denied = _denied(s, start, end)
            if denied:                      # "not a rupee over 3000", "3000 se upar bilkul nahi": a strict cap
                op, (start, end) = "max", denied
        _set_price(p, op or "max", v)
        s.claim(start, end, "price")
        s.hits.append({"label": "price", "i": start, "j": end, "field": "price", "value": [op or "max", v], "emit": ""})
    return bare


DENY_BEFORE = {"not", "no", "nothing", "never", "cant", "can't", "cannot", "dont", "don't", "won't", "wont"}
DENY_AFTER = {"nahi", "nahin", "na", "mat"}
DENY_GAP = {"bilkul", "ek", "rupaya", "rupee", "bhi", "kuch", "jaana", "jana", "chahiye", "a", "single", "absolutely",
            "go", "spend", "pay", "even", "one"}


def _denied(s: _State, i: int, j: int) -> tuple[int, int] | None:
    """An "above" cue that is denied, as the span to claim: a negation just before it with only filler between
    ("not a rupee over", "can't go above"), or "nahi" after it ("se upar bilkul nahi")."""
    k = i
    while k > 0 and i - k < 4 and s.toks[k - 1] in DENY_GAP:
        k -= 1
    if k > 0 and s.toks[k - 1] in DENY_BEFORE:
        k -= 1
        while k > 0 and s.toks[k - 1] in DENY_GAP:
            k -= 1
        return k, j
    k = j
    while k < s.n and k < j + 5 and s.toks[k] in DENY_GAP:
        k += 1
    return (i, k + 1) if k < s.n and s.toks[k] in DENY_AFTER else None


def _set_price(p: RuleParse, op: str, v: float) -> None:
    if op == "min":
        p.price_min = v
    elif op == "around":
        p.price_min, p.price_max = round(v * 0.8), round(v * 1.2)
    else:
        p.price_max = v


def _multiword_brands(s: _State, lex: lx.Lexicon) -> None:
    """Brands of two or more words go before category and colour words ("pepe jeans", "red label")."""
    for i, j, v in s.scan(lex.brands):
        if j - i >= 2:
            h = s.hit("brand", i, j, "brand_key", v[0])
            h["weak"], h["groups"] = bool(v[3]) if len(v) > 3 else False, v[2]


def _categories(s: _State, p: RuleParse, lex: lx.Lexicon) -> list[dict]:
    found = s.scan(lex.category)
    hits = []
    for i, j, v in found:
        w = s.words(i, j)
        if w in SPEC_NOUNS and i > 0 and s.owner[i - 1] in ("unit", "spec"):
            continue                       # "8 gb ram", "40 hour battery": a spec, not the product
        nxt = s.toks[j + 1] if s.toks[j:j + 1] == ["and"] and j + 1 < s.n else (s.toks[j] if j < s.n else "")
        prv = s.toks[i - 2] if i >= 2 and s.toks[i - 1] == "and" else (s.toks[i - 1] if i else "")
        if w in lex.colours and len(found) > 1 and (nxt in lex.colours or prv in lex.colours):
            continue                       # "cream and pink saree": a colour next to another colour
        hits.append(s.hit("category", i, j, "type", v))
    return hits


def _gender(s: _State, p: RuleParse, lex: lx.Lexicon) -> None:
    for i, j, g in s.scan(lex.gender):
        if p.gender is None:
            p.gender = g
        s.hit("gender", i, j, "gender", g, emit=g if s.words(i, j) in HINGLISH_GENDER else None)
    for i, j, g in s.scan(lex.relations):
        before = s.ending(_REL_BEFORE, i)
        after = s.at(_REL_AFTER, j, need_free=False)
        if before or after or p.gift:
            if p.gender is None:
                p.gender = g
            s.hit("relation", i, j, "gender", g, emit=g)


_REL_BEFORE = lx.Table()
_REL_AFTER = lx.Table()
_FOR = lx.Table()
_POST_FOR = lx.Table()
_BY = lx.Table()
_FIT = lx.Table()
_MAKER = lx.Table()
for _t, _ws in ((_REL_BEFORE, REL_BEFORE), (_REL_AFTER, REL_AFTER), (_FOR, FOR_CUES), (_POST_FOR, POST_FOR),
                (_BY, BY_CUES), (_FIT, FIT_CUES), (_MAKER, MAKER_CUES)):
    for _w in _ws:
        _t.add(_w, True)


def _resolve_group(s: _State, p: RuleParse, cats: list[dict], models: list[dict], lex: lx.Lexicon) -> None:
    """Head-noun rule, then gender and modifiers narrow an ambiguous type."""
    if not cats:
        if models:
            p.group, p.groups, p.type, p.group_conf = "mobiles", ["mobiles"], "smartphone", 0.9
        return
    p.category_words = [h["emit"] for h in cats]
    modifier = []
    for k, h in enumerate(cats):
        gap_from = cats[k - 1]["j"] if k > 0 else None
        before_for = gap_from is not None and any(s.at(_FOR, x, need_free=False) for x in range(gap_from, h["i"]))
        post = s.at(_POST_FOR, h["j"], need_free=False)
        later = k < len(cats) - 1
        negated = s.ending(lex.negation_before, h["i"]) or s.at(lex.negation_after, h["j"], need_free=False)
        for_after = post and k > 0 and s.words(h["j"], post[0]) in ("ke liye", "keliye")   # "joote office ke liye"
        modifier.append(bool(before_for or (post and later) or for_after or negated))
    heads = [h for h, mod in zip(cats, modifier) if not mod] or cats
    head = heads[-1]
    others = [h for h in cats if h is not head]
    groups = [(g, sh) for g, sh in head["value"]["groups"]]
    p.type = head["value"]["type"]
    # a modifier that names a device narrows "charger" to laptop chargers in "laptop charger"
    for o in others:
        og = o["value"]["groups"][0][0] if o["value"]["groups"] else None
        if o["value"]["type"] in DEVICE_TYPES and og and any(g == og for g, _ in groups) and len(groups) > 1:
            groups = [(g, sh) for g, sh in groups if g == og] + [(g, sh) for g, sh in groups if g != og]
            break
    if p.gender in ("men", "women"):
        drop = "womens_clothing" if p.gender == "men" else "mens_clothing"
        if any(g == drop for g, _ in groups) and len(groups) > 1:
            groups = [(g, sh) for g, sh in groups if g != drop]
    # The category filter keeps every group that holds a real share of this type's products, until they cover
    # GROUP_COVER of them: a word like "shoes" is 88% footwear and 12% sports in the catalog, and a filter on
    # footwear alone would hide the sports shoes for good.
    total = sum(sh for _, sh in groups) or 1.0
    keep, cum = [], 0.0
    for g, sh in groups:
        if keep and (cum >= GROUP_COVER * total or len(keep) >= 4):
            break
        keep.append(g)
        cum += sh
    p.groups, p.group = keep, keep[0]
    p.group_conf = round(groups[0][1] / total, 3)
    for o in others:                       # "lego stormtrooper key chain", "clogs from crocs": also a brand
        b = lex.brands.get(s.words(o["i"], o["j"]))
        if b:
            h = s.hit("brand", o["i"], o["j"], "brand_key", b[0])
            h["weak"], h["groups"] = bool(b[3]) if len(b) > 3 else False, b[2]
    # "iphone 15 cover": the model becomes what the accessory fits
    if models and p.type not in DEVICE_TYPES:
        p.slots["fits_model"] = models[0]["value"]
        for m in models:
            m["accessory_of"] = True       # the phone's brand is not the accessory's maker
        if "mobiles" in p.groups:
            p.groups = ["mobiles"] + [g for g in p.groups if g not in ("mobiles", "laptops_computers")]
            p.group = "mobiles"
    elif models:
        p.known_item = True


def _bare_prices(s: _State, p: RuleParse, bare: list, lex: lx.Lexicon) -> None:
    if p.price_max is not None or p.price_min is not None:
        return
    for v, i, j in bare:
        if not s.free(i, j):
            continue
        prev = s.toks[i - 1] if i > 0 else ""
        nxt = s.toks[j] if j < s.n else ""
        if prev in BLOCK_PREV or (prev and re.search(r"[a-z]\d|\d[a-z]", prev)) or prev in lex.brands or \
                s.toks[i] in PURITY or "." in s.toks[i] or prev in ("-", "/", "x") or \
                (len(prev) <= 3 and prev.isalpha() and prev not in lex.filler and s.owner[i - 1] is None):
            continue                       # "bm 3000", "pm 245": a model code
        # "shoes 2000", "2000 wale shoes": a budget ends the message or leads into a connector or the product;
        # "104 keys", "360 degree", "176 count" count something else
        if nxt and nxt not in PRICE_NEXT_OK and nxt not in lex.filler and nxt not in lex.currency and \
                s.owner[j] != "category":
            continue
        if int(v) in YEARISH and v == int(v) and any(t in s.toks for t in ("edition", "latest", "year", "model",
                                                                           "published", "of")):
            continue
        if p.group == "digital" or p.type == "gift card":
            p.slots["face_value"] = v
            s.hit("slot", i, j, "face_value", v)
            return
        lo, hi = 100.0, 300000.0
        band = lex.price_bands.get(p.group or "")
        if band:
            lo, hi = max(50.0, band[0] * 0.5), band[2] * 1.5
        if v < 50 or not lo <= v <= hi:
            continue
        p.price_max, p.price_guess = v, True
        s.claim(i, j, "price")
        s.hits.append({"label": "price", "i": i, "j": j, "field": "price", "value": ["guess", v], "emit": ""})
        return


def _name_units(s: _State, p: RuleParse, units: list[dict], specs: list[dict]) -> None:
    """Give each number-with-unit its slot name, read through the group."""
    g = p.group
    gbs = [u for u in units if u["field"] == "gb"]
    for u in units:
        k, v, op = u["field"], u["value"], u["op"]
        nxt = u.get("nxt") or (s.toks[u["j"]] if u["j"] < s.n else "")
        name = None
        if k == "gb":
            if nxt == "ram":
                name = "ram_gb"
                s.claim(u["j"], u["j"] + 1, "unit")
            elif nxt in ("ssd", "hdd", "storage", "rom", "internal", "emmc", "ufs"):
                name = "storage_gb"
                if nxt in ("ssd", "hdd"):
                    p.slots["storage_type"] = nxt.upper()
                if not u.get("nxt"):
                    s.claim(u["j"], u["j"] + 1, "unit")
            elif len(gbs) >= 2:
                name = "ram_gb" if v == min(x["value"] for x in gbs) else "storage_gb"
            else:
                name = "ram_gb" if v <= 24 and g in ("mobiles", "laptops_computers") and p.type in DEVICE_TYPES \
                    else "storage_gb"
        elif k == "mah":
            name = "battery_mah"
        elif k == "mp":
            name = "camera_mp" if g == "mobiles" else "megapixels"
        elif k == "inch":
            name = {"bags_watches_accessories": "laptop_inches"}.get(g, "screen_inches" if g in (
                "tv_cameras_wearables", "laptops_computers", "mobiles", None) else "size_inches")
        elif k == "kg":
            name, v = ("pack_weight_g", v * 1000) if g == "grocery" else ("weight_kg", v)
        elif k == "g":
            name, v = ("pack_weight_g", v) if g == "grocery" else ("weight_g", v)
        elif k == "ml":
            name = "volume_ml" if g in ("beauty", "grocery") else "volume_ml"
        elif k == "l":
            name, v = ("volume_ml", v * 1000) if g in ("grocery", "beauty") else ("capacity_litres", v)
        elif k == "w":
            name = "wattage"
        elif k == "hours":
            name, op = "battery_hours", ("min" if op == "eq" else op)
        elif k == "pages":
            name = "pages"
        elif k in ("year", "month", "age"):
            if g == "digital" and k == "year":
                name = "licence_years"
            else:
                yrs = v / 12 if k == "month" else v
                lo = u.get("low")
                if lo is not None and k == "month":
                    lo = lo / 12
                p.slots["age"] = {"min": lo if lo is not None else yrs, "max": yrs}
                continue
        elif k in ("count", "pairs"):
            name = "pack_count"
        elif k == "devices":
            name = "devices"
        elif k == "mm":
            name = "thickness_mm"
        elif k == "m":
            name = "length_m"
        elif k in ("seater", "star", "jars", "burners", "cm", "ft", "hz"):
            name = {"star": "star_rating", "cm": "size_cm"}.get(k, k)
        if name:
            val = int(v) if float(v).is_integer() else v
            p.slots[name] = val if op == "eq" else {op: val}
    for h in specs:
        f, v = h["field"], h["value"]
        if f == "ram_gb":
            p.slots["ram_gb"], p.slots["storage_gb"] = v, h["storage_gb"]
        elif f == "size" and isinstance(v, str):
            p.slots["size"] = v.upper()
        else:
            p.slots[f] = v
    for h in s.hits:
        if h["field"] == "resolution":
            p.slots["resolution"] = h["value"]


def _values(s: _State, p: RuleParse, lex: lx.Lexicon) -> None:
    g = p.group
    look = g is None or g in LOOK_GROUPS
    for i, j, v in s.scan(lex.sort):
        if p.sort is None:
            p.sort = v
        s.hit("sort", i, j, "sort", v, emit="")
    for i, j, v in s.scan(lex.features):
        s.hit("feature", i, j, v, True, emit=v.replace("_", " ") if v != "has_5g" else "5g")
        p.slots[v] = True
    if look:
        for i, j, v in s.scan(lex.occasions):
            s.hit("occasion", i, j, "occasion", v, emit=v if s.words(i, j) != v and not s.words(i, j).isascii()
                  else None)
        for i, j, v in s.scan(lex.patterns):
            s.hit("pattern", i, j, "pattern", v, emit=v)
    for i, j, v in s.scan(lex.materials):
        s.hit("material", i, j, "material", v, emit=v)
    for i, j, v in s.scan(lex.sizes):
        w = s.words(i, j)
        if len(w) <= 1 or (w in ("small", "medium", "large", "single", "double") and g not in (
                "womens_clothing", "mens_clothing", "home_kitchen", "sports")):
            continue
        p.slots.setdefault("size", v)
        s.hit("size", i, j, "size", v)
    if g in ("books", None) or p.type in ("book", "novel"):
        for i, j, v in s.scan(lex.book_formats):
            p.slots["format"] = v
            s.hit("slot", i, j, "format", v)
        bookish = g == "books" or any(t in s.toks for t in ("book", "books", "novel", "novels", "kitab", "kitaab"))
        if bookish:
            for i, j, v in s.scan(lex.book_languages):
                p.slots["language"] = v
                s.hit("slot", i, j, "language", v)
        for i, j, _ in s.scan(lex.exams):
            p.slots.setdefault("exam", s.words(i, j))
            s.hit("slot", i, j, "exam", s.words(i, j))
        for i, j, _ in s.scan(lex.boards):
            p.slots.setdefault("board", s.words(i, j))
            s.hit("slot", i, j, "board", s.words(i, j))
    if g in ("digital", "laptops_computers", "toys_baby") or p.type in ("gift card", "antivirus", "office", "game"):
        for i, j, v in s.scan(lex.platforms):
            p.slots["platform"] = v
            s.hit("slot", i, j, "platform", v)
    for i, j, v in s.scan(lex.age_bands):
        if g in ("toys_baby", "books", None) or s.words(i, j) in ("toddler", "toddlers", "newborn", "infant"):
            p.slots.setdefault("age", {"min": v[0], "max": v[1]})
    if g == "tv_cameras_wearables" or p.type == "tv":
        for i, j, v in s.scan(lex.room_screen):
            p.slots.setdefault("screen_inches", {"min": v[0], "max": v[1], "guess": True})
            s.hit("slot", i, j, "room", s.words(i, j))
    car = g == "car_bike" or bool(s.scan(lex.vehicle_context, need_free=False))
    if car:
        for i, j, _ in s.scan(lex.vehicles):
            p.slots.setdefault("fits_vehicle", s.words(i, j))
            s.hit("vehicle", i, j, "fits_vehicle", s.words(i, j))
    # "paraben free", "sulphate free": a free-from claim the catalog states in text
    for i in range(1, s.n):
        if s.toks[i] == "free" and s.free(i - 1, i + 1) and s.toks[i - 1].isalpha():
            p.slots.setdefault("free_from", []).append(s.toks[i - 1])
            s.hit("slot", i - 1, i + 1, "free_from", s.toks[i - 1])


def _colours(s: _State, p: RuleParse, lex: lx.Lexicon) -> None:
    blocked = set()
    for i, j, _ in s.scan(lex.not_colour, need_free=False):
        blocked |= set(range(i, j))
    for i, j, shade in s.scan(lex.colours):
        if blocked & set(range(i, j)):
            continue
        s.hit("colour", i, j, "colors", shade, emit=shade)


def _people(s: _State, p: RuleParse, lex: lx.Lexicon) -> None:
    for i in range(s.n):
        if not s.free(i, i + 1):
            continue
        by = s.at(_BY, i, need_free=False)
        if by:
            m = s.at(lex.authors, by[0])
            if m:
                s.claim(i, by[0], "cue")
                s.hit("author", by[0], m[0], "author_key", m[1][0])
    for i, j, v in s.scan(lex.authors):
        if j - i >= 2:
            s.hit("author", i, j, "author_key", v[0])
    for i, j, v in s.scan(lex.brands):
        h = s.hit("brand", i, j, "brand_key", v[0])
        h["weak"], h["groups"] = bool(v[3]) if len(v) > 3 else False, v[2]


def _roles(s: _State, p: RuleParse, lex: lx.Lexicon) -> None:
    """How each brand is meant, and "like X" named products."""
    for h in s.hits:
        if h["label"] not in ("brand", "model"):
            continue
        if h["label"] == "brand":
            accessory = bool(p.type) and bool(set(p.type.split()) & ACCESSORY_WORDS)
            maker_cue = s.ending(_MAKER, h["i"]) is not None
            fit_cue = s.ending(_FIT, h["i"]) is not None or (
                h["i"] > 0 and s.toks[h["i"] - 1] in ("my", "the") and s.ending(_FIT, h["i"] - 1) is not None)
            if not maker_cue and p.group not in (None, "books") and (
                    (fit_cue and accessory) or (s.words(h["i"], h["j"]) in DEVICE_MAKERS and accessory)):
                h["role"] = "fits"         # "cover for iphone", "dell charger": what it fits, not who made it
                p.slots.setdefault("fits_brand", h["value"])
                continue
        like_before = s.ending(lex.like_cues, h["i"])
        like_after = s.at(lex.like_cues, h["j"], need_free=False) if h["label"] == "brand" else None
        logo_after = s.at(lex.logo_cues, h["j"], need_free=False)
        if like_before or (like_after and s.words(h["j"], like_after[0]) not in ("type", "style")):
            h["role"] = "compared"
            cue = like_before[0] if like_before else h["j"]
            s.claim(*((cue, h["i"]) if like_before else (h["j"], like_after[0])), "cue")
        elif logo_after:
            h["role"] = "logo"
        else:
            h["role"] = "maker"
    # "books like atomic habits": the words after a like cue name a product
    for i in range(s.n):
        m = s.at(lex.like_cues, i, need_free=False)
        if not m or s.toks[i] in ("type", "style"):
            continue
        j = m[0]
        if j < s.n and s.toks[j] == "the":
            j += 1
        if j < s.n and s.toks[j] in DEICTIC:      # "like this photo", "like these" point at the screen
            continue
        k = j
        while k < s.n and s.owner[k] in (None, "brand", "model", "author") and s.toks[k] not in lex.filler \
                and s.toks[k] not in NAME_STOP:
            k += 1
        if k - j >= 2:
            p.named_product = s.words(j, k)
            s.claim(i, j, "cue")
            for h in s.hits:
                if j <= h["i"] < k:
                    h["in_name"] = True
                    h["role"] = "named"
            break


def _negation(s: _State, p: RuleParse, lex: lx.Lexicon) -> None:
    for h in s.hits:
        if h["label"] not in ("colour", "material", "brand", "pattern", "diet", "category", "occasion"):
            continue
        b = s.ending(lex.negation_before, h["i"])
        a = s.at(lex.negation_after, h["j"], need_free=False)
        if b and (b[0] == h["i"] or all(o in (None, "cue") for o in s.owner[b[0]:h["i"]])):
            s.claim(b[0], h["i"], "neg")
            h["neg"] = True
        elif a and all(o is None for o in s.owner[h["j"]:a[0]]):
            s.claim(h["j"], a[0], "neg")
            h["neg"] = True


def _collect(s: _State, p: RuleParse, lex: lx.Lexicon) -> None:
    def ex(field, value):
        vals = p.exclude.setdefault(field, [])
        if value not in vals:
            vals.append(value)

    def add(lst, value):
        if value not in lst:
            lst.append(value)

    for h in s.hits:
        f, v, neg = h["field"], h["value"], h.get("neg")
        lab = h["label"]
        if lab == "colour":
            fam = lex.colour_family.get(v, v)
            if neg:
                ex("color_family", fam)
            elif p.group not in COLOUR_GROUPS_NO:
                add(p.colours, v)
                add(p.colour_families, fam)
        elif lab == "material":
            ex("material", v) if neg else add(p.materials, v)
        elif lab == "pattern":
            ex("pattern", v) if neg else add(p.patterns, v)
        elif lab == "occasion":
            ex("occasion", v) if neg else add(p.occasions, v)
        elif lab == "diet":
            if neg and v == "non-veg":
                add(p.diet, "veg")
            elif neg:
                ex("diet", v)
            else:
                add(p.diet, v)
        elif lab == "category" and neg:
            ex("type", v["type"] or "")
        elif lab == "author":
            add(p.authors, v)
            p.group_hint = p.group_hint or "books"
        elif h.get("in_name"):
            continue
        elif lab in ("brand", "model") and (h.get("brand") or lab == "brand") and not h.get("accessory_of"):
            b = h.get("brand") if lab == "model" else v
            role = h.get("role", "maker")
            if role == "fits":
                continue
            if neg:
                ex("brand_key", b)
            elif role == "compared":
                add(p.brands_compared, b)
            elif role == "logo":
                add(p.logo_brands, b)
            elif lab == "brand" and (h.get("weak") or (p.group and h.get("groups") and p.group not in h["groups"])):
                add(p.brands_soft, b)
            else:
                add(p.brands, b)
            if not p.group and lab == "brand" and h.get("groups"):
                p.group_hint = p.group_hint or h["groups"][0]
        if lab == "model" and not p.group_hint:
            p.group_hint = "mobiles"
    for f in list(p.exclude):
        if not p.exclude[f] or p.exclude[f] == [""]:
            del p.exclude[f]


def _text(s: _State, p: RuleParse, lex: lx.Lexicon) -> None:
    """Search text: leftover words plus English forms of found values; budget, filler and negated values out."""
    drop = {"price", "sort", "neg", "cue", "filler", "command"}
    by_start = {h["i"]: h for h in s.hits}
    for i, j, _ in s.scan(lex.filler):
        s.claim(i, j, "filler")
    out, i = [], 0
    while i < s.n:
        h = by_start.get(i)
        if h and (s.owner[i] not in drop or h.get("role") == "compared") and not h.get("neg"):
            if h["label"] == "category" and h["value"]["type"]:
                emit = h["value"]["type"] if not s.words(h["i"], h["j"]).isascii() or \
                    s.words(h["i"], h["j"]) in _HINGLISH_CATEGORY else h["emit"]
            else:
                emit = h["emit"]
            if emit:
                out.append(emit)
            i = max(h["j"], i + 1)
            continue
        if h and h.get("neg"):
            i = max(h["j"], i + 1)
            continue
        if s.owner[i] is None:
            out.append(s.toks[i])
            p.keywords.append(s.toks[i])
        i += 1
    p.search_text = " ".join(dict.fromkeys(" ".join(out).split()) if len(out) > 12 else out).strip()
    if p.named_product and p.named_product not in " ".join(dict.fromkeys(p.search_text.split())):
        p.search_text = (p.search_text + " " + p.named_product).strip()


# Hinglish category words: the search text gets their English type instead
_HINGLISH_CATEGORY = {
    "joote", "joota", "jootey", "jutte", "chappal", "chappals", "chapal", "jutti", "juti", "ghadi", "ghari", "chashma",
    "batua", "thaila", "jhola", "anguthi", "angoothi", "haar", "kangan", "chudi", "choodi", "chudiyan", "churi",
    "payal", "pajeb", "nath", "chawal", "chaawal", "aata", "daal", "cheeni", "chini", "shakkar", "gud", "namak", "chai",
    "chai patti", "chaipatti", "haldi", "mirchi", "mirch", "jeera", "tel", "sarson ka tel", "shahad", "shehad",
    "achaar", "achar", "badam", "kaju", "akhrot", "kishmish", "khajur", "pankha", "kukar", "tava", "bartan", "chadar",
    "chaddar", "takiya", "razai", "rajai", "kambal", "parda", "parde", "tauliya", "dari", "surma", "rassi", "khilona",
    "khilone", "gudiya", "kalam", "kitab", "kitaab", "kitabein", "pustak", "mixie", "lower", "copy", "register",
    "banian", "baniyan", "ganji", "frock", "kapde", "kapda", "gehne", "zevar", "itar", "attar", "fridge", "ac",
}


def parse(text: str, profile: str | None = None) -> RuleParse:
    t0 = time.perf_counter()
    lex = lx.load(profile) if profile else s_lex()
    norm = normalize(text)
    p = RuleParse(text=text, norm=norm)
    s = _State(norm)
    if not s.n:
        return p
    _flags(s, p, lex)
    cmd = " ".join(t for t in s.toks if t not in lex.filler)
    if s.n <= 6 and (norm in lex.commands or norm in lex.sort):
        cmd = norm                          # "aur dikhao" is all filler words, but as a whole it is a command
    if cmd in lex.commands or cmd in lex.sort:
        p.command = lex.commands.get(cmd)
        p.sort = lex.sort.get(cmd)
        p.command_only = True
    models = _phone_models(s, p, norm, lex)
    specs = _specs(s, p, norm)
    _resolutions(s, lex)
    units = _units(s, lex)
    bare = _prices(s, p, lex)
    _multiword_brands(s, lex)
    for i, j, v in s.scan(lex.diet):          # "sugar free", "without sugar" before "sugar" the product
        s.hit("diet", i, j, "diet", v)
    cats = _categories(s, p, lex)
    _gender(s, p, lex)
    _resolve_group(s, p, cats, models, lex)
    _bare_prices(s, p, bare, lex)
    _name_units(s, p, units, specs)
    _values(s, p, lex)
    _colours(s, p, lex)
    _people(s, p, lex)
    _roles(s, p, lex)
    _negation(s, p, lex)
    _collect(s, p, lex)
    _text(s, p, lex)
    if not p.group and any(k in p.slots for k in ("class", "board", "exam")):
        p.group_hint = p.group_hint or "books"
    if not p.group and not p.command_only and len(s.toks) <= 5 and (p.brands or p.authors or models) and \
            len(p.keywords) <= 3:
        p.known_item = True
    p.spans = [(h["label"] + ("!" if h.get("neg") else ""), " ".join(s.toks[h["i"]:h["j"]]), str(h["value"]))
               for h in sorted(s.hits, key=lambda h: h["i"])]
    p.ms = round((time.perf_counter() - t0) * 1000, 3)
    return p


if __name__ == "__main__":
    import json
    for q in sys.argv[1:] or ["neela kurta 500 tak"]:
        r = parse(q)
        print(json.dumps(r.model_dump(exclude={"spans"}, exclude_defaults=True), ensure_ascii=False, indent=1))
        print("spans:", r.spans)
