"""The router (Phase 5, step 5.7; docs/01 "Routing", docs/05 "From answers to action", docs/12 degradation).

    d = route("neela kurta 500 tak", session)          # -> Decision
    python -X utf8 -m backend.app.understand.router "neela kurta 500 tak" [--session s.json] [--no-search]

One turn: rules, then Laya (skipped for pure commands and blocklisted off-topic openers), then the routing table,
then the plan and, for searches, the engine. No HTTP here; `/turn` is Phase 7.

Routing table as built

  shortcut  command_only ("show more", "sort by rating")  sort_or_page, no Laya
  shortcut  off-topic blocklist ("write an essay")        canned redirect, no Laya
  intent confidence >= intent_high                        follow the top intent
  intent_low <= confidence < intent_high                  top intent, safe variant: refine and similar_to run as a
                                                          new search with the old filters kept as soft filters
  confidence < intent_low                                 slow path: `slow_path` hook (the Qwen rewrite,
                                                          generate/writer.py, wired in route()); with no rewrite,
                                                          clarify with chips (and a broad result when the message
                                                          names a product type)
  Laya missing, failing or past its deadline              rules only (level 2): new search unless command_only

  new_search        planner plan + apply_laya; search
  refine            merge(last plan, new plan) + apply_laya; search (no last plan: new search)
  sort_or_page      a new sort word re-runs the last plan with that sort; otherwise the next page of the saved
                    order, no search; "start over" clears the session
  similar_to        anchor from the reference (below); the message's new constraints apply on top
  product_question  the products meant (ordinal, focus, or all shown) and the question: kind answer_needed
  compare           ordinals if two or more, else all shown: kind answer_needed. With nothing on screen and no
                    named product, both run as a new search with needs_explanation set
  chitchat          canned reply from a small table, never free text
  out_of_scope      fixed polite redirect
  specificity 0     a search still runs, plus 3-4 clarifying chips from the category profile
  medical words     on a product question: the fixed docs/12 reply; on a search: the same line as a notice

resolve_reference

  last_results       refine and questions: the shown set; similar_to: centroid of the top 3 shown image vectors
                     (text anchor on the first when none has an image)
  one_shown_product  ordinal in the message ("second", "doosre", "last"), else the focus, else ask which
  uploaded_image     the session's photo vector; none uploaded: ask for one
  named_product      keyword search on the parsed name; the top hit is the anchor when it shares most of the
                     name's words, else a new search on the name
  none               the focus when there is one (similar_to), else nothing

apply_laya (config/retrieval.yaml `laya_plan`, each switchable): see the function.

merge for refine (each rule has a test in backend/tests/test_router.py)

  | New message has                      | Result                                                       |
  |--------------------------------------|--------------------------------------------------------------|
  | a value of a field the old plan has  | replaces it (colour, brand, pattern, gender, material...)    |
  | a value of a field it lacks          | added                                                        |
  | a different group                    | group, type and search text replaced                          |
  | an exclusion ("not nike")            | added to the old exclusions                                  |
  | a budget                             | replaces the old budget                                      |
  | "cheaper" with no number             | max price = cheaper_share x median price shown; sort stays   |
  | a sort word                          | replaces the sort                                            |
  | a slot (size, RAM ...)               | replaces that slot                                           |
  | anything                             | page goes back to 1                                          |
  The search text is the old one without the replaced values, plus the new words that are not reference words.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from backend.app import config
from backend.app.memory.session import Session, short_title
from backend.app.retrieve.plan import Anchor, QueryPlan, Weights
from backend.app.retrieve.profiles import get_profile, weights_for
from backend.app.understand import planner, questions, state as state_mod
from backend.app.understand.laya_agent import LayaUnavailable, get_agent
from backend.app.understand.rules import RuleParse, parse
from backend.app.understand.text import normalize

log = logging.getLogger("cartly.router")

ORDINALS = {"first": 0, "1st": 0, "pehla": 0, "pehle": 0, "pehli": 0, "second": 1, "2nd": 1, "doosra": 1,
            "doosre": 1, "doosri": 1, "dusra": 1, "dusre": 1, "dusri": 1, "third": 2, "3rd": 2, "teesra": 2,
            "teesre": 2, "teesri": 2, "fourth": 3, "4th": 3, "chautha": 3, "chauthe": 3, "fifth": 4, "5th": 4,
            "last": -1, "aakhri": -1, "akhri": -1}
REF_WORDS = {"more", "like", "similar", "same", "these", "this", "that", "those", "it", "them", "one", "ones",
             "the", "show", "me", "but", "in", "with", "some", "only", "inse", "isse", "iske", "inke", "unse", "thoda",
             "jaisa", "jaisi", "jaise", "wala", "wali", "wale", "waala", "dikhao", "aur", "compare", "vs", "and",
             "or", "which", "is", "are", "of", "to", "a", "an", "ye", "yeh", "wo", "woh", "isme", "inme", "kuch",
             "chahiye", "please", "pls", "lekin", "par", "magar", "any", "other", "options", "now", "also"} | set(ORDINALS)
CHIP_LABELS = {"budget": "Any budget?", "gender": "For men or women?", "occasion": "For which occasion?",
               "fabric": "Any fabric?", "fit": "Which fit?", "use": "What will you use it for?", "size": "Which size?",
               "type": "Which type?", "style": "Which style?", "brand": "Any brand?", "main_use": "Main use?",
               "screen_size": "Screen size?", "form": "In-ear or over-ear?", "room": "For which room?",
               "concern": "For which concern?", "skin_type": "Skin type?", "sport": "Which sport?",
               "level": "Beginner or pro?", "age": "For what age?", "vehicle": "For which vehicle?",
               "pack_size": "Pack size?", "topic": "Which topic?", "language": "Which language?",
               "diet": "Any diet need?", "platform": "Which platform?", "length": "How long?", "value": "Which value?",
               "category": "What are you looking for?"}
DEFAULT_CHIPS = ["category", "budget", "gender"]
CHITCHAT = [  # (words, reply); first match wins
    ({"thanks", "thank", "thankyou", "thx", "shukriya", "dhanyavaad", "dhanyawad"},
     "Happy to help. Tell me what you'd like to find next."),
    ({"bye", "goodbye", "alvida", "tata"}, "Bye! Come back any time you need something."),
    ({"who", "what", "kaun", "kya", "help", "madad", "can"},
     "I'm Cartly. Tell me what you're shopping for, with a budget or a photo if you like, and I'll find it on "
     "Amazon India."),
]
CHITCHAT_DEFAULT = "Hi! What are you shopping for today?"
REDIRECT = "I can only help with shopping on Amazon India. Tell me a product you're looking for."
MEDICAL = ("Cartly can't advise on health or safety. Please check with a doctor; the listing's own details are "
           "shown below.")
RESET_REPLY = "Cleared. What are you looking for?"
NO_MORE = "That's everything for this search. Try changing a filter."
NOTHING_YET = "Search for something first, then I can sort or page it."
ASK_IMAGE = "Upload a photo and I'll find similar products."


@dataclass
class Decision:
    kind: str                          # search, reorder, answer_needed, canned, clarify, ask_which
    route: str                         # the path taken: an intent, "command", "blocklist", "slow_path" ...
    reason: str = ""
    plan: QueryPlan | None = None
    targets: list[str] = field(default_factory=list)
    chips: list[dict] = field(default_factory=list)
    reply: str | None = None
    notice: str | None = None
    answers: dict | None = None        # Laya's calibrated answers
    needs_explanation: bool = False
    degraded: int = 0                  # docs/12 level: 2 = Laya off
    result: dict | None = None         # the engine's result for searches
    timings_ms: dict = field(default_factory=dict)

    def to_dict(self, items: int = 12) -> dict:
        out = {k: v for k, v in self.__dict__.items() if k not in ("plan", "result")}
        out["plan"] = self.plan.model_dump(exclude_defaults=True) if self.plan else None
        if self.result is not None:
            out["items"] = [{"asin": r["asin"], "title": (r.get("payload") or {}).get("title"),
                             "price_inr": (r.get("payload") or {}).get("price_inr"), "reasons": r.get("reasons")}
                            for r in self.result.get("items", [])[:items]]
            out["relax_message"] = self.result.get("message")
        return out


# ---------------------------------------------------------------- helpers

def _thresholds() -> dict:
    t = (config.settings().get("laya") or {}).get("thresholds") or {}
    return {"intent_high": 0.75, "intent_low": 0.45, "category_l1_trust": 0.30, "brand_role_trust": 0.30, **t}


def _laya_cfg() -> dict:
    return {"brand_role": True, "visual_intent": True, "visual_gain": 0.25, "visual_max": 0.6,
            "budget_strictness": True, "category_l1": True, "cheaper_share": 0.8, "books_budget": "ignore",
            **(config.retrieval().get("laya_plan") or {})}


def ordinals(message: str) -> list[int]:
    return [ORDINALS[t] for t in normalize(message).split() if t in ORDINALS]


def _pick(seq: list, i: int):
    try:
        return seq[i]
    except IndexError:
        return None


def clean_words(text: str) -> str:
    return " ".join(w for w in (text or "").split() if w not in REF_WORDS)


def _drop_words(text: str, values: list[str]) -> str:
    for v in values:
        text = re.sub(rf"(?<!\S){re.escape(str(v).lower())}(?!\S)", " ", text)
    return " ".join(text.split())


def _brands(p: RuleParse) -> list[str]:
    return list(dict.fromkeys(p.brands + p.brands_soft + p.brands_compared + p.logo_brands))


def chips_for(profile: str | None) -> list[dict]:
    keys = (get_profile(profile).get("chips") if profile else None) or DEFAULT_CHIPS
    return [{"key": k, "label": CHIP_LABELS.get(k, k.replace("_", " ").capitalize() + "?")} for k in keys[:4]]


def _remove(d: dict, field_: str, values: list[str]) -> None:
    left = [v for v in d.get(field_, []) if v not in values]
    if left:
        d[field_] = left
    else:
        d.pop(field_, None)


# ---------------------------------------------------------------- apply_laya

def apply_laya(plan: QueryPlan, p: RuleParse, ans: dict | None, cfg: dict | None = None,
               th: dict | None = None, presets: dict | None = None,
               modes: dict | None = None) -> tuple[QueryPlan, list[str]]:
    """Change only what each Laya answer is about. Returns the new plan and short notes (for logs and eval).

    brand_role (above brand_role_trust; a brand must be mentioned)
      made_by_brand          every mentioned brand becomes a hard brand_key filter (out of boosts and logo)
      logo_or_print_on_item  brand out of hard filters; logo_brands boost, brand_key kept as a light boost;
                             "logo print" added to the search text when no logo word is there
      compared_against       brand out of filters and boosts, into exclude
      no_brand               a brand filter the parser added is dropped (misread words)
    visual_intent      image weight = base + gain * (p - 0.5) * 2, clipped to [0, visual_max], others rescaled;
                       never for profiles whose image role is minimal
    budget_strictness  0 drops a guessed budget; 1 makes the budget a preference (no filter) and turns a bare
                       "cheap" sort back to relevance; 2 as the parser says; 3 never relaxed
    category_l1        only when asked (no group found): above category_l1_trust, added the way
                       `understand.category` says; "unclear" adds nothing
    """
    if not ans:
        return plan, []
    cfg = cfg or _laya_cfg()
    th = th or _thresholds()
    plan = plan.model_copy(deep=True)
    notes = []
    hard, boosts = plan.hard_filters, plan.boosts

    br = ans.get("brand_role")
    brands = _brands(p)
    if cfg["brand_role"] and br and brands and br["confidence"] >= th["brand_role_trust"]:
        role = br["choice"]
        if role == "made_by_brand":
            hard["brand_key"] = list(dict.fromkeys((hard.get("brand_key") or []) + brands))
            _remove(boosts, "brand_key", brands)
            _remove(boosts, "logo_brands", brands)
            notes.append("brand: maker filter")
        elif role == "logo_or_print_on_item":
            _remove(hard, "brand_key", brands)
            boosts["logo_brands"] = list(dict.fromkeys((boosts.get("logo_brands") or []) + brands))
            boosts["brand_key"] = list(dict.fromkeys((boosts.get("brand_key") or []) + brands))
            if not re.search(r"\b(logo|print|printed|design)\b", plan.search_text):
                plan.search_text = f"{plan.search_text} logo print".strip()
            notes.append("brand: logo boost")
        elif role == "compared_against":
            _remove(hard, "brand_key", brands)
            _remove(boosts, "brand_key", brands)
            _remove(boosts, "logo_brands", brands)
            plan.exclude["brand_key"] = list(dict.fromkeys((plan.exclude.get("brand_key") or []) + brands))
            plan.search_text = _drop_words(plan.search_text, brands)
            notes.append("brand: excluded (compared)")
        elif role == "no_brand" and p.brands:
            _remove(hard, "brand_key", p.brands)
            notes.append("brand: parser brand dropped")

    cat = ans.get("category_l1")
    if cfg["category_l1"] and cat and not p.group and cat["choice"] != "unclear" and \
            cat["confidence"] >= th["category_l1_trust"]:
        mode = {**(config.retrieval().get("understand") or {}), **(modes or {})}.get("category", "boost")
        (hard if mode == "filter" else boosts)["category_l1"] = [cat["choice"]]
        plan.profile = plan.profile or cat["choice"]
        notes.append(f"category: {cat['choice']}")

    vis = ans.get("visual_intent")
    prof = get_profile(plan.profile)
    if cfg["visual_intent"] and vis and prof.get("image_role") != "minimal":
        w = weights_for(plan, presets or config.retrieval()["presets"])
        img = min(cfg["visual_max"], max(0.0, w["img"] + cfg["visual_gain"] * (vis["probability"] - 0.5) * 2))
        rest = w["txt"] + w["sparse"]
        k = (1 - img) / rest if rest else 0.0
        plan.weights = Weights(img=round(img, 4), txt=round(w["txt"] * k, 4), sparse=round(w["sparse"] * k, 4))
        notes.append(f"img weight {w['img']:.2f}->{img:.2f}")

    bs = ans.get("budget_strictness")
    if cfg["budget_strictness"] and bs:
        level = bs["choice"]
        has_price = plan.price.max_inr is not None or plan.price.min_inr is not None
        if level == 0 and p.price_guess and has_price:
            plan.price.max_inr = plan.price.min_inr = None
            plan.slots.pop("price_guess", None)
            notes.append("budget: guessed number dropped")
        elif level == 1:
            if has_price:
                plan.price.filter = False
                notes.append("budget: preference only")
            elif plan.sort == "price_asc" and p.sort == "price_asc":
                plan.sort = "relevance"
                plan.slots["cheap_wish"] = True
                notes.append("budget: cheap wish, relevance sort")
        elif level == 3 and has_price:
            plan.price.relax = False
            notes.append("budget: strict")
    return plan, notes


def books_budget(plan: QueryPlan, cfg: dict | None = None) -> tuple[QueryPlan, str | None]:
    """Books carry almost no ₹ price, so a budget would hide them all (your call 2026-10-18: ignore it)."""
    cfg = cfg or _laya_cfg()
    is_books = plan.profile == "books" or plan.hard_filters.get("category_l1") == ["books"]
    if cfg.get("books_budget", "ignore") != "ignore" or not is_books or \
            (plan.price.max_inr is None and plan.price.min_inr is None):
        return plan, None
    plan = plan.model_copy(deep=True)
    plan.price.max_inr = plan.price.min_inr = None
    return plan, "Most books here have no ₹ price, so the budget is not applied"


# ---------------------------------------------------------------- merge

FIELD_DICTS = ("hard_filters", "soft_filters", "boosts")


def merge(old: QueryPlan, new: QueryPlan, p: RuleParse, shown_prices: list | None = None,
          cfg: dict | None = None) -> QueryPlan:
    """Refine: new constraints replace old ones of the same kind, other kinds are kept (table in the docstring)."""
    cfg = cfg or _laya_cfg()
    out = old.model_copy(deep=True)
    replaced: list[str] = []
    new_group = p.group and p.group != old.profile
    for dname in FIELD_DICTS:
        for f, vals in getattr(new, dname).items():
            for od in FIELD_DICTS:
                old_vals = getattr(out, od).pop(f, None)
                if old_vals:
                    replaced += old_vals
            getattr(out, dname)[f] = list(vals)
    if new_group:
        out.profile = new.profile
        if not any("type" in getattr(new, od) for od in FIELD_DICTS):
            for od in FIELD_DICTS:
                getattr(out, od).pop("type", None)
    for f, vals in new.exclude.items():
        out.exclude[f] = list(dict.fromkeys((out.exclude.get(f) or []) + vals))
    if new.price.max_inr is not None or new.price.min_inr is not None:
        out.price = new.price.model_copy()
    elif p.sort == "price_asc":
        prices = [x for x in (shown_prices or []) if x]
        if prices:
            out.price.max_inr = round(cfg["cheaper_share"] * statistics.median(prices))
            out.price.min_inr = None
            new = new.model_copy(update={"sort": "relevance"})
    if new.sort != "relevance":
        out.sort = new.sort
    out.slots.update({k: v for k, v in new.slots.items()})
    out.page = 1
    out.intent = "refine"
    new_words = clean_words(new.search_text)
    if new_group or p.type:
        out.search_text = new_words or new.search_text
    else:
        out.search_text = " ".join(dict.fromkeys((_drop_words(old.search_text, replaced) + " " + new_words).split()))
    return out


# ---------------------------------------------------------------- the router

def _default_search(profile: str | None):
    def run(plan: QueryPlan, img_vec=None) -> dict:
        from backend.app.retrieve.engine import search
        return search(plan, profile=profile, img_vec=img_vec)
    return run


def _default_lookup(profile: str | None):
    def run(asins: list[str]) -> list[tuple[dict | None, Any]]:
        from backend.app.retrieve import ids
        from backend.app.retrieve.engine import payload_cache
        c = payload_cache(profile)
        return [c.get(ids.point_id(a)) for a in asins]
    return run


class Router:
    """laya: an agent with .predict(state, qs), None to load the configured one, or False for rules only.
    search(plan, img_vec=None) -> engine result; lookup(asins) -> [(payload, img_vec)]; slow_path(message, parse,
    session) -> a rewritten message or None (Phase 6 plugs the Qwen rewrite in here)."""

    def __init__(self, laya=None, search: Callable | None = None, lookup: Callable | None = None,
                 slow_path: Callable | None = None, profile: str | None = None, run_search: bool = True,
                 modes: dict | None = None, cfg: dict | None = None):
        self.profile = profile
        self.modes = modes            # overrides config/retrieval.yaml `understand` (the 5.8 filter or boost check)
        self._laya = laya
        self.search_fn = search or _default_search(profile)
        self.lookup = lookup or _default_lookup(profile)
        self.slow_path = slow_path
        self.run_search = run_search
        self.cfg = {**_laya_cfg(), **(cfg or {})}
        self.th = _thresholds()

    @property
    def laya(self):
        if self._laya is None:
            self._laya = get_agent() or False
        return self._laya

    # ---- entry

    def route(self, message: str, session: Session, image_vec=None, _rewritten: bool = False) -> Decision:
        t0 = time.perf_counter()
        if not _rewritten:
            session.note_message(message)
        if image_vec is not None:
            session.image_vec = [float(x) for x in image_vec]
        p = parse(message, self.profile)
        tm = {"rules": round((time.perf_counter() - t0) * 1000, 2)}

        if p.command_only:
            d = self._sort_or_page(p, None, session, "command")
        elif p.off_topic:
            d = Decision("canned", "out_of_scope", "blocklist", reply=REDIRECT)
        else:
            ans, degraded, why = None, 0, ""
            t1 = time.perf_counter()
            agent = self.laya
            if agent:
                st = state_mod.build(message, p, session.context())
                try:
                    ans = agent.predict(st, questions.pack(category_found=bool(p.type)))
                except LayaUnavailable as e:
                    degraded, why = 2, str(e)
                    log.warning("Laya unavailable (%s): rules-only route", e)
            else:
                degraded, why = 2, "Laya not loaded"
            tm["laya"] = round((time.perf_counter() - t1) * 1000, 2)
            d = self._dispatch(message, p, ans, session, _rewritten)
            d.degraded = degraded
            if degraded:
                d.reason = f"rules only ({why}); " + d.reason
            d.answers = ans
            d.needs_explanation = d.needs_explanation or bool(
                ans and ans.get("needs_explanation", {}).get("probability", 0) >= 0.5)
        d.timings_ms = {**tm, **d.timings_ms, "total": round((time.perf_counter() - t0) * 1000, 2)}
        if d.kind in ("search", "reorder", "answer_needed", "clarify", "ask_which"):
            session.last_intent = d.route if d.route in questions.QUESTIONS["intent"]["criteria"] else \
                session.last_intent
        return d

    def _dispatch(self, message, p, ans, session, rewritten) -> Decision:
        if ans is None:
            return self._new_search(p, None, session, "rules only")
        top, conf = ans["intent"]["choice"], ans["intent"]["confidence"]
        if conf < self.th["intent_low"]:
            if self.slow_path and not rewritten:
                text = self.slow_path(message, p, session)
                if text:
                    return self.route(text, session, _rewritten=True)
            d = Decision("clarify", "slow_path", f"intent {top} at {conf:.2f}", chips=chips_for(p.group))
            if p.type or p.group:
                s = self._new_search(p, ans, session, "broad result next to the chips")
                d.plan, d.result, d.timings_ms = s.plan, s.result, s.timings_ms
            return d
        safe = conf < self.th["intent_high"]
        why = f"intent {top} at {conf:.2f}" + (" (safe variant)" if safe else "")
        if safe and top in ("refine", "similar_to"):
            return self._new_search(p, ans, session, why, keep_old_soft=True)
        if top == "new_search":
            return self._new_search(p, ans, session, why)
        if top == "refine":
            return self._refine(p, ans, session, why)
        if top == "sort_or_page":
            return self._sort_or_page(p, ans, session, why)
        if top == "similar_to":
            return self._similar(message, p, ans, session, why)
        if top in ("product_question", "compare"):
            return self._question(message, p, ans, session, top, why)
        if top == "chitchat":
            return Decision("canned", "chitchat", why, reply=chitchat_reply(message))
        return Decision("canned", "out_of_scope", why, reply=REDIRECT)

    # ---- paths

    def _finish_search(self, plan: QueryPlan, p: RuleParse, ans, session: Session, route: str, why: str,
                       img_vec=None, notes=None) -> Decision:
        plan, notice = books_budget(plan, self.cfg)
        d = Decision("search", route, why + (f"; {', '.join(notes)}" if notes else ""), plan=plan, notice=notice)
        if p.medical:
            d.notice = MEDICAL
        spec = (ans or {}).get("specificity")
        if spec and spec["choice"] == 0:
            d.chips = chips_for(plan.profile)
        if self.run_search:
            t = time.perf_counter()
            d.result = self.search_fn(plan, img_vec=img_vec)
            d.timings_ms["search"] = round((time.perf_counter() - t) * 1000, 2)
            session.set_results(d.result.get("items", []), d.result.get("order"))
        session.last_plan = plan
        session.last_query = plan.search_text or session.last_query
        return d

    def _new_search(self, p, ans, session, why, keep_old_soft=False) -> Decision:
        plan = planner.to_plan(p, self.profile, self.modes)
        if keep_old_soft and session.last_plan is not None:
            old = session.last_plan
            for d in (old.hard_filters, old.soft_filters):
                for f, vals in d.items():
                    if not any(f in x for x in (plan.hard_filters, plan.soft_filters, plan.boosts)):
                        plan.soft_filters[f] = list(vals)
            if not p.type:
                plan.search_text = " ".join(dict.fromkeys(
                    (old.search_text + " " + clean_words(plan.search_text)).split()))
                plan.profile = plan.profile or old.profile
        plan, notes = apply_laya(plan, p, ans, self.cfg, self.th, modes=self.modes)
        return self._finish_search(plan, p, ans, session, "new_search", why, notes=notes)

    def _refine(self, p, ans, session, why) -> Decision:
        if session.last_plan is None:
            return self._new_search(p, ans, session, why + "; nothing to refine")
        new = planner.to_plan(p, self.profile, self.modes)
        plan = merge(session.last_plan, new, p, session.shown_prices, self.cfg)
        plan, notes = apply_laya(plan, p, ans, self.cfg, self.th, modes=self.modes)
        return self._finish_search(plan, p, ans, session, "refine", why, notes=notes)

    def _sort_or_page(self, p, ans, session, why) -> Decision:
        if p.command == "reset":
            session.reset()
            return Decision("canned", "sort_or_page", why + "; reset", reply=RESET_REPLY)
        if session.last_plan is None:
            if p.command_only:
                return Decision("canned", "sort_or_page", why + "; nothing on screen", reply=NOTHING_YET)
            return self._new_search(p, ans, session, why + "; nothing on screen")
        if p.sort and p.sort != session.last_plan.sort:
            plan = session.last_plan.model_copy(update={"sort": p.sort, "page": 1}, deep=True)
            return self._finish_search(plan, p, ans, session, "sort_or_page", why + "; re-sorted")
        shown = config.retrieval()["lists"]["shown"]
        page = session.page + 1
        ids = session.result_ids[(page - 1) * shown: page * shown]
        if not ids:
            return Decision("canned", "sort_or_page", why + "; no more results", reply=NO_MORE,
                            plan=session.last_plan)
        looked = self.lookup(ids) if self.run_search else [(None, None)] * len(ids)
        result_ids = session.result_ids
        session.set_results([{"asin": a, "payload": pl or {}} for a, (pl, _v) in zip(ids, looked)], result_ids, page)
        return Decision("reorder", "sort_or_page", why + f"; page {page}", plan=session.last_plan, targets=ids)

    def resolve_reference(self, ref: str, message: str, p: RuleParse, session: Session, intent: str) -> dict:
        """{"kind": "asin" | "vector" | "ask_which" | "ask_image" | "text" | "none", ...}"""
        if ref == "one_shown_product":
            o = ordinals(message)
            asin = _pick(session.shown, o[0]) if o else session.focus_asin
            return {"kind": "asin", "asin": asin} if asin else {"kind": "ask_which"}
        if ref == "last_results" and session.shown:
            if intent != "similar_to":
                return {"kind": "set", "asins": list(session.shown)}
            top = session.shown[:3]
            vecs = [v for _pl, v in self.lookup(top) if v is not None] if self.run_search else []
            if vecs:
                import numpy as np
                c = np.mean(np.stack([np.asarray(v, dtype=np.float32) for v in vecs]), axis=0)
                return {"kind": "vector", "vec": c / (np.linalg.norm(c) or 1.0)}
            return {"kind": "asin", "asin": top[0]}
        if ref == "uploaded_image":
            return {"kind": "vector", "vec": session.image_vec} if session.has_image else {"kind": "ask_image"}
        if ref == "named_product" and p.named_product:
            hit = self._named(p.named_product)
            return {"kind": "asin", "asin": hit} if hit else {"kind": "text", "text": p.named_product}
        if intent == "similar_to" and session.focus_asin:
            return {"kind": "asin", "asin": session.focus_asin}
        return {"kind": "none"}

    def _named(self, name: str) -> str | None:
        if not self.run_search:
            return None
        res = self.search_fn(QueryPlan(search_text=name), img_vec=None)
        items = res.get("items") or []
        if not items:
            return None
        want = set(normalize(name).split())
        title = set(normalize((items[0].get("payload") or {}).get("title") or "").split())
        return items[0]["asin"] if want and len(want & title) / len(want) >= 0.6 else None

    def _similar(self, message, p, ans, session, why) -> Decision:
        ref = ans.get("reference", {}).get("choice", "none")
        r = self.resolve_reference(ref, message, p, session, "similar_to")
        if r["kind"] == "ask_which":
            return Decision("ask_which", "similar_to", why + "; no product picked", targets=list(session.shown))
        if r["kind"] == "ask_image":
            return Decision("clarify", "similar_to", why + "; no photo", reply=ASK_IMAGE)
        plan = planner.to_plan(p, self.profile, self.modes)
        plan.intent = "similar_to"
        plan.search_text = clean_words(plan.search_text) if r["kind"] != "text" else r["text"]
        plan, notes = apply_laya(plan, p, ans, self.cfg, self.th, modes=self.modes)
        img_vec = None
        if r["kind"] == "asin":
            plan.anchor = Anchor(asin=r["asin"], use="both")
            session.set_focus(r["asin"])
        elif r["kind"] == "vector":
            img_vec = r["vec"]
            if plan.weights is None and not plan.profile:
                plan.weights = Weights(**config.retrieval()["presets"]["visual"])
        elif r["kind"] == "none":
            return self._new_search(p, ans, session, why + "; nothing to anchor on")
        return self._finish_search(plan, p, ans, session, "similar_to", why + f"; anchor {r['kind']}",
                                   img_vec=img_vec, notes=notes)

    def _question(self, message, p, ans, session, intent, why) -> Decision:
        ref = ans.get("reference", {}).get("choice", "none")
        o = ordinals(message)
        targets: list[str] = []
        if o and session.shown:
            targets = [a for a in (_pick(session.shown, i) for i in o) if a]
            if intent == "compare" and len(targets) < 2:
                targets = [] if not session.focus_asin else list(dict.fromkeys(targets + [session.focus_asin]))
        if not targets:
            r = self.resolve_reference(ref, message, p, session, intent)
            if r["kind"] == "ask_which":
                return Decision("ask_which", intent, why + "; no product picked", targets=list(session.shown))
            if r["kind"] == "asin":
                targets = [r["asin"]]
            elif r["kind"] == "set":
                targets = r["asins"]
            elif session.focus_asin and intent == "product_question":
                targets = [session.focus_asin]
            elif session.shown:
                targets = list(session.shown)
        if not targets:
            d = self._new_search(p, ans, session, why + "; nothing on screen, searching")
            d.needs_explanation = True
            return d
        if len(targets) == 1:
            session.set_focus(targets[0])
        if p.medical:
            return Decision("canned", intent, why + "; medical", targets=targets, reply=MEDICAL)
        return Decision("answer_needed", intent, why, plan=session.last_plan, targets=targets,
                        needs_explanation=True)


def chitchat_reply(message: str) -> str:
    words = set(normalize(message).split())
    for keys, reply in CHITCHAT:
        if words & keys:
            return reply
    return CHITCHAT_DEFAULT


_ROUTER: Router | None = None


def route(message: str, session: Session, uploaded_image=None) -> Decision:
    """The router with the configured Laya and engine. uploaded_image: the photo's SigLIP2 vector (Phase 7 encodes)."""
    global _ROUTER
    if _ROUTER is None:
        slow = None
        if config.settings().get("qwen", {}).get("enabled"):
            from backend.app.generate.writer import get_writer
            slow = get_writer().rewrite        # a down server returns None at once: chips, as before Phase 6
        _ROUTER = Router(profile=config.profile_name(), slow_path=slow)
    return _ROUTER.route(message, session, uploaded_image)


def main():
    ap = argparse.ArgumentParser(description="Route one message; --session keeps state between calls.")
    ap.add_argument("message")
    ap.add_argument("--session", help="JSON file holding the session (created if missing)")
    ap.add_argument("--no-search", action="store_true", help="plan only; do not call the engine")
    ap.add_argument("--no-laya", action="store_true", help="rules only (degradation level 2)")
    ap.add_argument("--profile", default=None, help="data profile: lite or full")
    a = ap.parse_args()
    import os
    s = Session()
    if a.session and os.path.exists(a.session):
        s = Session.model_validate_json(open(a.session, encoding="utf-8").read())
    r = Router(laya=False if a.no_laya else None, profile=a.profile or config.profile_name(),
               run_search=not a.no_search)
    d = r.route(a.message, s)
    out = d.to_dict()
    if out.get("answers"):
        out["answers"] = {q: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items() if k != "probs"}
                          for q, x in out["answers"].items()}
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    if a.session:
        with open(a.session, "w", encoding="utf-8") as fh:
            fh.write(s.model_dump_json(exclude={"image_vec"}, indent=1))


if __name__ == "__main__":
    main()
