"""The rule parser's lexicon: config/lexicon.yaml (hand-written, English and Hinglish) merged with
<data_dir>/lexicon.json (built from the catalog by scripts/understand/build_lexicon.py).

Every table maps a phrase key (backend.app.understand.text.key) to a value, so the parser looks phrases up by
token n-grams instead of running thousands of regexes. A missing lexicon.json leaves the catalog tables empty:
the parser still runs, it just knows no brands or authors.
"""

import json
from dataclasses import dataclass, field
from functools import lru_cache

import yaml

from backend.app import config
from backend.app.understand.text import key


@dataclass
class Table:
    """Phrase key -> value, with the longest phrase length for n-gram lookups."""
    d: dict = field(default_factory=dict)
    maxn: int = 1

    def add(self, phrase: str, value) -> None:
        k = key(phrase)
        if k and k not in self.d:          # first writer wins, so hand entries added first take precedence
            self.d[k] = value
            self.maxn = max(self.maxn, len(k.split()))

    def get(self, k: str):
        return self.d.get(k)

    def __contains__(self, k: str) -> bool:
        return k in self.d


def _inverse(sec: dict | None) -> Table:
    """{canonical: [phrase, ...]} -> phrase -> canonical (the canonical word itself included)."""
    t = Table()
    for canon, phrases in (sec or {}).items():
        t.add(str(canon), canon)
        for p in phrases or []:
            t.add(str(p), canon)
    return t


def _direct(sec: dict | None) -> Table:
    t = Table()
    for k, v in (sec or {}).items():
        t.add(str(k), v)
    return t


def _set(sec: list | None) -> Table:
    t = Table()
    for p in sec or []:
        t.add(str(p), True)
    return t


@dataclass
class Lexicon:
    raw: dict
    colours: Table
    colour_family: dict
    not_colour: Table
    category: Table          # phrase -> {"type": str | None, "groups": [[group, share], ...]}
    gender: Table
    relations: Table
    sort: Table
    commands: Table
    patterns: Table
    materials: Table
    occasions: Table
    diet: Table
    features: Table
    resolutions: Table
    sizes: Table
    book_languages: Table
    book_formats: Table
    platforms: Table
    exams: Table
    boards: Table
    age_bands: Table
    room_screen: Table
    vehicles: Table
    vehicle_context: Table
    brands: Table            # key -> [brand_key, products, [groups], weak]
    authors: Table           # key -> [author_key, books]
    off_topic: Table
    medical: Table
    like_cues: Table
    logo_cues: Table
    gift_cues: Table
    negation_before: Table
    negation_after: Table
    filler: Table
    price_max_before: Table
    price_min_before: Table
    price_around_before: Table
    price_max_after: Table
    price_min_after: Table
    price_around_after: Table
    currency: Table
    multipliers: dict
    not_price_units: set
    price_bands: dict        # group -> [p02, p50, p98]
    gender_coverage: dict    # group -> share of products with a gender tag
    known_groups: set


def _category(raw: dict, cat: dict) -> Table:
    t = Table()
    types = {k: v for k, v in (cat.get("types") or {}).items()}
    for phrase, v in (raw.get("category_terms") or {}).items():     # hand terms first: they win
        if isinstance(v, dict):
            typ, grp = v.get("type"), v.get("group")
            groups = [[grp, 1.0]] if grp else types.get(key(typ or ""))
        else:
            typ, groups = v, types.get(key(str(v)))
        if groups:
            t.add(str(phrase), {"type": key(typ) if typ else None, "groups": groups})
    for phrase, groups in (raw.get("group_terms") or {}).items():
        t.add(str(phrase), {"type": None, "groups": [[g, round(1 / len(groups), 3)] for g in groups]})
    for typ, groups in types.items():
        t.add(typ, {"type": typ, "groups": groups})
    return t


@lru_cache(maxsize=2)
def load(profile: str | None = None) -> Lexicon:
    raw = yaml.safe_load(open(config.CONFIG_DIR / "lexicon.yaml", encoding="utf-8"))
    path = config.data_dir(profile) / "lexicon.json"
    cat = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    vehicles = _set(raw.get("vehicles"))
    for v in cat.get("vehicles") or []:
        vehicles.add(v, True)
    brands, authors = Table(), Table()
    for k, v in (cat.get("brands") or {}).items():
        brands.add(k, v)
    for k, v in (cat.get("authors") or {}).items():
        authors.add(k, v)

    return Lexicon(
        raw=raw,
        colours=_direct(raw.get("colours")),
        colour_family=dict(raw.get("colour_family") or {}),
        not_colour=_set(raw.get("not_colour")),
        category=_category(raw, cat),
        gender=_inverse(raw.get("gender")),
        relations=_inverse(raw.get("relations")),
        sort=_inverse(raw.get("sort")),
        commands=_inverse(raw.get("commands")),
        patterns=_inverse(raw.get("patterns")),
        materials=_inverse(raw.get("materials")),
        occasions=_inverse(raw.get("occasions")),
        diet=_inverse(raw.get("diet")),
        features=_inverse(raw.get("features")),
        resolutions=_direct(raw.get("resolutions")),
        sizes=_direct(raw.get("sizes")),
        book_languages=_direct(raw.get("book_languages")),
        book_formats=_direct(raw.get("book_formats")),
        platforms=_direct(raw.get("platforms")),
        exams=_set(raw.get("exams")),
        boards=_set(raw.get("boards")),
        age_bands=_direct(raw.get("age_bands")),
        room_screen=_direct(raw.get("room_screen")),
        vehicles=vehicles,
        vehicle_context=_set(raw.get("vehicle_context")),
        brands=brands,
        authors=authors,
        off_topic=_set(raw.get("off_topic")),
        medical=_set(raw.get("fixed_reply_medical")),
        like_cues=_set(raw.get("like_cues")),
        logo_cues=_set(raw.get("logo_cues")),
        gift_cues=_set(raw.get("gift_cues")),
        negation_before=_set(raw.get("negation_before")),
        negation_after=_set(raw.get("negation_after")),
        filler=_set(raw.get("filler")),
        price_max_before=_set(raw.get("price_max_before")),
        price_min_before=_set(raw.get("price_min_before")),
        price_around_before=_set(raw.get("price_around_before")),
        price_max_after=_set(raw.get("price_max_after")),
        price_min_after=_set(raw.get("price_min_after")),
        price_around_after=_set(raw.get("price_around_after")),
        currency=_set(raw.get("currency")),
        multipliers={key(str(k)): v for k, v in (raw.get("multipliers") or {}).items()},
        not_price_units={key(str(u)) for u in raw.get("not_price_units") or []},
        price_bands=dict(cat.get("price") or {}),
        gender_coverage=dict(cat.get("gender") or {}),
        known_groups=set((config.category_profiles().get("profiles") or {}).keys()),
    )
