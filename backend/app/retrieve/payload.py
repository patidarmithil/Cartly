"""What each Qdrant point carries, built from one catalog.parquet row. Shared by the index build and the ranker."""

import json
import math
import re

# field -> Qdrant payload index type. Every field a plan may filter on is here.
INDEXED = {
    "asin": "keyword",
    "category_l1": "keyword",
    "category_l2": "keyword",
    "brand_key": "keyword",       # brand, lower-case
    "author_key": "keyword",      # books: author, lower-case
    "gender": "keyword",
    "color_family": "keyword",    # list
    "colors": "keyword",          # list, exact shade names
    "pattern": "keyword",
    "logo_brands": "keyword",     # list, lower-case
    "topics": "keyword",          # list
    "audience": "keyword",
    "diet": "keyword",            # list
    "veg_mark": "keyword",
    "image_role": "keyword",
    "has_image": "bool",
    "has_vec_img": "bool",
    "price_inr": "float",
    "unit_price": "float",
    "rating": "float",
    "rating_count": "integer",
    "quality_score": "float",
    "accessory": "bool",          # device groups: an accessory, not the device (accessory_of below; Phase 8)
}

# Returned with results, not indexed.
CARD = ["title", "brand", "author", "image_url", "url", "mrp_inr", "discount_pct", "caption", "text_source",
        "popularity", "value", "discount", "quality_known", "unit_price_per", "best_for", "style", "occasion",
        "material", "image_text", "attrs", "variant_count"]


def _clean(v):
    """numpy arrays to lists, NaN to None, numpy scalars to Python."""
    if v is None:
        return None
    if hasattr(v, "tolist"):
        v = v.tolist()
    if isinstance(v, float) and math.isnan(v):
        return None
    if isinstance(v, list):
        return [x for x in (_clean(x) for x in v) if x not in (None, "")]
    if isinstance(v, dict):  # attrs JSON may hold NaN, which Qdrant rejects
        return {k: c for k, c in ((k, _clean(x)) for k, x in v.items()) if c is not None}
    return v


# Groups where a device ask competes with its accessories (the profiles with device_before_accessory).
DEVICE_GROUPS = {"mobiles", "laptops_computers", "tv_cameras_wearables"}
# category_l2 values that are always the device, or always an accessory, whatever the title says.
DEVICE_L2 = {"Smartphones", "Laptops", "Televisions", "Cameras", "Tablets", "Monitors"}
ACCESSORY_L2 = {"Cases & Covers", "Screen Guards", "Power Banks", "Phone Armbands", "Mobile Accessories",
                "TV Accessories", "Camera Accessories", "Tripod Accessories", "Camera Cleaning", "Flash Accessories",
                "Digital Camera Accessories", "Video Camera Accessories", "Computer Accessories", "Mice",
                "Camera Cases & Bags", "Tripods & Monopods", "Memory Cards"}
# Accessory nouns, looked for in the first 12 title words; "for"/"compatible" in the first 6 ("Case for iPhone 14").
# "glass" and "battery" alone are left out: phone titles say "Glass Green" and "3-Day Battery Life".
_ACC_TITLE = re.compile(r"\b(cases?|covers?|back cover|protector|guard|screenguard|tempered|charger|cable|adapter|"
                        r"tripod|holder|stand|mount|strap|skin|pouch|sleeve|bag|backpack|power bank|armband|stylus|"
                        r"ring light|selfie stick|remote|bracket|keyboard|mouse|cooling pad|dock|hub|table|desk|tray|silicone|"
                        r"rubber|magnifier|bumper|sticker|decal|cleaning|cleaner|wipes|"
                        r"sd card|memory card|pen ?drive)\b")
_ACC_FOR = re.compile(r"\b(for|compatible|designed for|fits)\b")


def accessory_of(title: str | None, category_l1: str | None, category_l2: str | None) -> bool:
    """True for an accessory in a device group: a cover, guard or charger rather than the phone, laptop or TV.
    Measured on the full catalog (Phase 8): 2-4% of Smartphones, Laptops and Televisions listings match the title
    rule, so those category_l2 values are always devices; covers, guards and the like are always accessories."""
    if category_l1 not in DEVICE_GROUPS or category_l2 in DEVICE_L2:
        return False
    if category_l2 in ACCESSORY_L2:
        return True
    w = re.sub(r"[^a-z0-9 ]+", " ", (title or "").lower()).split()
    return bool(_ACC_TITLE.search(" ".join(w[:12])) or _ACC_FOR.search(" ".join(w[:6])))


def build_payload(row: dict) -> dict:
    p = {}
    for k in list(INDEXED) + CARD:
        if k in ("brand_key", "author_key", "accessory"):
            continue
        p[k] = _clean(row.get(k))
    p["brand_key"] = (p.get("brand") or "").strip().lower() or None
    p["author_key"] = (p.get("author") or "").strip().lower() or None
    if p.get("logo_brands"):
        p["logo_brands"] = [x.lower() for x in p["logo_brands"]]
    if isinstance(p.get("attrs"), str):
        try:
            p["attrs"] = _clean(json.loads(p["attrs"]))
        except ValueError:
            p["attrs"] = {}
    for k in ("pattern", "audience", "gender", "veg_mark", "image_text"):
        if p.get(k) == "":
            p[k] = None
    p["accessory"] = accessory_of(p.get("title"), p.get("category_l1"), p.get("category_l2"))
    return p
