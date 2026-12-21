"""Step 3.1b: find products filed in the wrong group, from what their titles say they are.

Usage: python -I -X utf8 s31b_group_check.py <catalog_base.parquet> <out group_fixes.parquet>

The source categories put some products in the wrong place: a knee support under beauty, a tent under cleaning
supplies, a car AC adapter under laptops. For each product this looks for the type words of every group
(TYPES in s31_rules.py) in the head of the title, the part before "for", "with", a comma or a pipe. A product is
flagged when its own group's words find nothing there but another group's words do, and the word found belongs
to that one group only ("tent" is sports; "gloves" or "cable" belong to several groups and prove nothing).
Extra phrases below cover products that no group's type list names yet.

The output lists asin, current and suggested group, and the phrase. It is applied when catalog.parquet is
written (step 3.8), so the earlier steps do not need to run again.
"""
import sys, os, re, ast, json
from collections import Counter

import pandas as pd

src, out = sys.argv[1], sys.argv[2]
here = os.path.dirname(os.path.abspath(__file__))
tree = ast.parse(open(os.path.join(here, "s31_rules.py"), encoding="utf-8").read())
TYPES = next(ast.literal_eval(n.value) for n in tree.body
             if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "TYPES")
# products the type lists do not name, seen filed in the wrong group in the G5 audit
EXTRA = {"sports": ["knee support", "knee cap", "ankle support", "thumb brace", "wrist support", "shaker bottle",
                    "shaker", "golf tees", "golf ball", "dartboard"],
         "car_bike": ["car ac adapter", "car adapter", "car vacuum"],
         "home_kitchen": ["washing machine belt", "bed canopy", "mosquito net", "cushion", "artificial flowers",
                          "dried flowers"],
         "grocery": ["food colour", "food color"],
         "beauty": ["face serum", "face cream", "night cream"]}
for g, ws in EXTRA.items():
    TYPES[g] = TYPES[g] + ws

owners = {}
for g, ws in TYPES.items():
    for w in ws:
        owners.setdefault(w, set()).add(g)
# single words mislead ("powder", "belt", "ring", "light" mean different things in different groups), so only
# phrases of two or more words count, plus single words that name one kind of product whatever the context
STRONG = {"saree", "kurta", "kurti", "lehenga", "sherwani", "smartwatch", "sunscreen", "shampoo", "toothpaste",
          "toothbrush", "lipstick", "kajal", "mascara", "eyeliner", "deodorant", "perfume", "diapers", "refrigerator",
          "microwave", "tent", "dumbbells", "dumbbell", "treadmill", "smartphone", "laptop", "router", "printer",
          "soundbar", "earbuds", "neckband", "projector", "cctv", "drone", "binoculars", "mangalsutra", "jhumka",
          "necklace", "earrings", "anklet", "sneakers", "loafers", "sandals", "slippers", "backpack", "handbag",
          "wallet", "sunglasses", "notebook", "stapler", "crayons", "ghee", "atta", "namkeen", "makhana", "antivirus"}
unique = {w: next(iter(gs)) for w, gs in owners.items() if len(gs) == 1 and (" " in w or w in STRONG)}


def rx(words):
    return re.compile(r"\b(" + "|".join(sorted(map(re.escape, words), key=len, reverse=True)) + r")\b", re.I)


R_OWN = {g: rx(ws) for g, ws in TYPES.items()}
R_UNIQUE = rx(unique)
# "Projector Ceiling Mount", "Saree Covers", "Toothbrush Holder": the phrase names what the product serves
R_SERVES = re.compile(r"\b(stand|mount|holder|covers?|bags?|cable|remote|stabili[sz]er|bracket|organi[sz]er|rail|"
                      r"case|kit|grip|rig|hanger|dori|rope|storage|watch|toy)\b", re.I)
R_KID = re.compile(r"\b(baby|babies|kids?|child|children|toddler|infant|new ?born|nursing|maternity|diaper)\b", re.I)
SKIP_MOVES = {("laptops_computers", "mobiles")}  # tablets live in laptops_computers, with their screen protectors
# phrases that read wrong too often when checked by eye: cloth face masks are accessories, screen protectors fit
# cameras and cars too, "projector" is often a projector screen, men also wear co-ord sets
AMBIGUOUS = {"face mask", "laptop table", "cleaning kit", "charger", "screen protector", "screen guard", "tempered glass", "projector", "co-ord set", "wall mount",
             "atta", "photo frame", "storage box", "notebook", "microwave", "toe ring", "back cover", "car seat",
             "baby food", "artificial flowers", "laptop", "mobile stand", "smart tv", "necklace", "air freshener",
             "phone holder", "art set", "smartphone", "cushion cover", "router", "flip cover", "bath tub", "tool kit",
             "hard drive"}
cat = pd.read_parquet(src, columns=["asin", "title", "category_l1", "category_l2"])
rows = []
for r in cat.itertuples(index=False):
    g = r.category_l1
    if g not in R_OWN or g == "books":
        continue
    pre = re.split(r"\b(?:for|compatible|suitable|fits)\b", r.title, maxsplit=1, flags=re.I)[0]
    head = re.split(r"\bwith\b|[,|(\[]| - ", pre, maxsplit=1, flags=re.I)[0]
    if R_OWN[g].search(head):
        continue
    hits = {unique[m.group(1).lower()] for m in R_UNIQUE.finditer(head)} - {g}
    if len(hits) == 1:
        m = next(m for m in R_UNIQUE.finditer(head) if unique[m.group(1).lower()] in hits)
        new = next(iter(hits))
        if m.group(1).lower() == "tent" and re.search(r"(?i)light|photo|studio", r.title):  # a photo light tent
            continue
        if (g, new) in SKIP_MOVES or R_SERVES.search(head[m.end():]) or m.group(1).lower() in AMBIGUOUS or \
                (g == "toys_baby" and (R_KID.search(r.title) or re.search(r"\b(chicco|pigeon|luvlap|luv lap|mee mee)\b",
                                                                         r.title, re.I))):
            continue
        rows.append({"asin": r.asin, "group": g, "sub": r.category_l2, "suggested_group": hits.pop(),
                     "phrase": m.group(1).lower(), "title": r.title})
fx = pd.DataFrame(rows)
fx.to_parquet(out, index=False)
moves = Counter(zip(fx.group, fx.suggested_group))
report = {"products": len(cat), "flagged": len(fx), "top_moves": [[f"{a} -> {b}", n] for (a, b), n in moves.most_common(25)],
          "top_phrases": Counter(fx.phrase).most_common(25)}
with open(os.path.splitext(out)[0] + "_report.json", "w", encoding="utf-8") as fh:
    json.dump(report, fh, indent=1)
print(json.dumps(report, indent=1))
