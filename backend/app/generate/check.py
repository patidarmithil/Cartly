"""The output check (docs/06 "Keeping it truthful", docs/12 section 3; Phase 6, step 6.3).

    idx = FactsIndex(facts)
    r = check(text, idx, "note")      # -> Checked(text, kept, dropped, faithful, format_ok, format_issues)

Qwen's output is split into units (sentences; for compare also the "- " lines). A unit is dropped when it states:

  number   a number that is not in what Qwen was given (prices, ratings, counts, specs; "2.1k" is 2100, "3,299"
           is 3299). Product numbers ("option 2", "#3") up to the number of products and "out of 5" are allowed
  brand    a known catalog brand, written with a capital, that is not in the facts (weak brand words are skipped)
  feature  a colour, material or feature word (lexicon: colours, materials, features) whose canonical value is
           not in the facts or the need
  claim    a health, safety or guarantee word not in the facts (docs/06 "Note style per group")
  cut      the output hit its token cap and this is the unfinished last unit

`faithful` is true when no unit failed for number, brand, feature or claim: the G4 "faithful before the check"
metric. `format_ok` is the G4 format metric: for note and answer one or two sentences and no list or markdown;
for compare one "- " line per product and at most two sentences after them; never a thinking block.
If nothing survives, `text` is empty and the caller shows the code-built headline alone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from backend.app.generate.facts import Facts
from backend.app.understand import lexicon
from backend.app.understand.text import normalize

CLAIM_WORDS = {"healthy", "healthier", "safe", "safer", "safest", "cure", "cures", "treat", "treats", "heal",
               "heals", "healing", "guarantee", "guaranteed", "guarantees", "clinically", "doctor", "doctors", "medical",
               "medicinal", "risk-free", "chemical-free", "toxin-free"}
FAITH_REASONS = {"number", "brand", "feature", "claim"}

_NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{2,3})+|\d+(?:\.\d+)?)(\s?k\b)?", re.I)
_INDEX = re.compile(r"\b(?:option|pick|product|no\.?|number|item|#)\s*#?(\d)\b", re.I)
_OUT_OF = re.compile(r"(?:/\s*5\b|\bout of 5\b)", re.I)
_SENT = re.compile(r"(?<=[.!?])\s+")
_THINK = re.compile(r"<think>.*?(</think>|$)", re.S)
_LIST = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_LINE_NO = re.compile(r"^\d+ \| ")
_MARKDOWN = re.compile(r"\*\*|__|^#{1,6}\s|```", re.M)


def numbers(text: str) -> set[float]:
    out = set()
    for m in _NUM.finditer(text or ""):
        v = float(m.group(1).replace(",", ""))
        if m.group(2):
            out.add(round(v * 1000, 1))
        else:
            out.add(round(v, 2))
    return out


@lru_cache(maxsize=1)
def _vocab():
    L = lexicon.load()
    brands = {k for k, v in L.brands.d.items() if not (isinstance(v, list) and len(v) > 3 and v[3])}
    feats: dict[str, str] = {}
    for table, tag in ((L.features, "f"), (L.materials, "m"), (L.colours, "c")):
        for k, v in table.d.items():
            feats[k] = f"{tag}:{v}"
    for shade, fam in L.colour_family.items():
        feats.setdefault(normalize(shade), f"c:{fam}")
    maxn = max(L.brands.maxn, L.features.maxn, L.materials.maxn, L.colours.maxn)
    return brands, feats, maxn


def _ngrams(toks: list[str], maxn: int):
    for n in range(maxn, 0, -1):
        for i in range(len(toks) - n + 1):
            yield i, n, " ".join(toks[i:i + n])


def feature_values(text: str) -> set[str]:
    _, feats, maxn = _vocab()
    toks, out, used = normalize(text).split(), set(), set()
    for i, n, g in _ngrams(toks, maxn):
        if g in feats and not used & set(range(i, i + n)):
            out.add(feats[g])
            used |= set(range(i, i + n))
    return out


def brands_named(text: str) -> set[str]:
    """Known brands written with a capital in the original text (so "a boat ride" is not boAt)."""
    brands, _, maxn = _vocab()
    words = re.findall(r"[\w'&+-]+", text or "")
    out = set()
    for i, n, _ in _ngrams(words, maxn):
        span = words[i:i + n]
        k = normalize(" ".join(span))
        if k in brands and span[0][:1].isupper():
            out.add(k)
    return out


class FactsIndex:
    def __init__(self, facts: Facts):
        self.facts = facts
        text = facts.text
        body = "\n".join([_LINE_NO.sub("", ln) for ln in facts.lines] + [facts.need, facts.question or ""])
        self.numbers = numbers(body)        # the "1 | " line numbers are not facts: "₹1" must not pass
        self.norm = normalize(text)
        self.words = set(re.findall(r"[a-z-]+", text.lower()))
        self.features = feature_values(text)
        self.n = len(facts.lines)

    def has_brand(self, b: str) -> bool:
        return re.search(rf"(?<!\w){re.escape(b)}(?!\w)", self.norm) is not None


def unit_issues(unit: str, idx: FactsIndex) -> list[str]:
    why = []
    probe = _OUT_OF.sub(" ", unit)
    allowed_idx = {float(m.group(1)) for m in _INDEX.finditer(probe) if 1 <= int(m.group(1)) <= max(idx.n, 1)}
    probe = _INDEX.sub(" ", probe)
    extra = numbers(probe) - idx.numbers - allowed_idx
    if extra:
        why.append("number")
    if any(not idx.has_brand(b) for b in brands_named(unit)):
        why.append("brand")
    if feature_values(unit) - idx.features:
        why.append("feature")
    if (set(re.findall(r"[a-z-]+", unit.lower())) & CLAIM_WORDS) - idx.words:     # "Home Safe" is a name
        why.append("claim")
    return why


def split_units(text: str, task: str) -> list[str]:
    units = []
    for ln in (text or "").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        if task == "compare" and ln.startswith("- "):
            units.append(ln)
        else:
            units.extend(s.strip() for s in _SENT.split(ln) if s.strip())
    return units


def strip_thinking(text: str) -> str:
    return _THINK.sub("", text or "").strip()


def format_issues(raw: str, task: str, n_products: int, finish_reason: str | None = None) -> list[str]:
    issues = []
    if "<think" in (raw or ""):
        issues.append("thinking block")
    text = strip_thinking(raw)
    if not text:
        return issues + ["empty"]
    if _MARKDOWN.search(text):
        issues.append("markdown")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if task == "compare":
        bullets = [ln for ln in lines if ln.startswith("- ")]
        rest = " ".join(ln for ln in lines if not ln.startswith("- "))
        if len(bullets) != max(n_products, 2):
            issues.append(f"{len(bullets)} product lines for {n_products} products")
        if len(split_units(rest, "note")) > 2:
            issues.append("too many closing sentences")
        if any(_LIST.match(ln) and not ln.startswith("- ") for ln in lines):
            issues.append("other list style")
    else:
        if any(_LIST.match(ln) for ln in lines):
            issues.append("list")
        n = len(split_units(text, task))
        if n > 2:
            issues.append(f"{n} sentences")
    if finish_reason == "length":
        issues.append("hit the token cap")
    return issues


@dataclass
class Checked:
    text: str
    kept: list[str] = field(default_factory=list)
    dropped: list[tuple[str, list[str]]] = field(default_factory=list)
    faithful: bool = True
    format_ok: bool = True
    format_issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"text": self.text, "dropped": [{"unit": u, "why": w} for u, w in self.dropped],
                "faithful": self.faithful, "format_ok": self.format_ok, "format_issues": self.format_issues}


def complete_unit(unit: str) -> bool:
    return unit.rstrip().endswith((".", "!", "?", '"', "'", ")")) or unit.startswith("- ")


def check(raw: str, idx: FactsIndex, task: str, finish_reason: str | None = None) -> Checked:
    fmt = format_issues(raw, task, idx.n, finish_reason)
    units = split_units(strip_thinking(raw), task)
    kept, dropped = [], []
    for i, u in enumerate(units):
        why = unit_issues(u, idx)
        if i == len(units) - 1 and finish_reason in ("length", "deadline") and not complete_unit(u):
            why.append("cut")
        (dropped.append((u, why)) if why else kept.append(u))
    faithful = not any(set(w) & FAITH_REASONS for _, w in dropped)
    sep = "\n" if task == "compare" else " "
    return Checked(text=sep.join(kept), kept=kept, dropped=dropped, faithful=faithful, format_ok=not fmt,
                   format_issues=fmt)
