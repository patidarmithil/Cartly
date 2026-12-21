"""Type a query plan, see results (Phase 4 tool).

    python -X utf8 -m backend.app.retrieve.cli [--profile lite|full] -q "black running shoes" --group footwear --max 3000
    python -X utf8 -m backend.app.retrieve.cli --plan plan.json
    python -X utf8 -m backend.app.retrieve.cli --plan-json '{"search_text": "money books", "profile": "books"}'
    python -X utf8 -m backend.app.retrieve.cli --like B0XXXXXXX
    python -X utf8 -m backend.app.retrieve.cli            # interactive: a plan JSON, plain text, or the flags above per line

--group sets both the category profile and a hard category_l1 filter. --soft/--boost/--hard take field=v1,v2 and repeat.
"""

import argparse
import json
import shlex
import sys

from backend.app.retrieve.plan import Anchor, QueryPlan


def _kv(items: list[str] | None) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for it in items or []:
        field, _, vals = it.partition("=")
        if not field or not vals:
            raise SystemExit(f"expected field=value, got {it!r}")
        out.setdefault(field.strip(), []).extend(v.strip() for v in vals.split(",") if v.strip())
    return out


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="cli", description="Cartly retrieval CLI")
    ap.add_argument("--profile", choices=["lite", "full"], default=None, help="data profile (default CARTLY_PROFILE or lite)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--plan", help="path to a plan JSON file")
    src.add_argument("--plan-json", help="plan as a JSON string")
    src.add_argument("-q", "--query", help="search text")
    ap.add_argument("--group", help="category profile and hard category_l1 filter")
    ap.add_argument("--max", type=float, help="budget, max ₹")
    ap.add_argument("--min", type=float, help="min ₹")
    ap.add_argument("--hard", action="append", help="hard filter field=v1,v2")
    ap.add_argument("--soft", action="append", help="soft filter field=v1,v2")
    ap.add_argument("--boost", action="append", help="boost field=v1,v2")
    ap.add_argument("--exclude", action="append", help="exclude field=v1,v2")
    ap.add_argument("--like", help="anchor ASIN (more like this; with -q: similar but changed)")
    ap.add_argument("--sort", choices=["relevance", "price_asc", "price_desc", "rating", "popularity"])
    ap.add_argument("--page", type=int, default=1)
    ap.add_argument("--no-rank", action="store_true")
    ap.add_argument("--no-relax", action="store_true")
    ap.add_argument("--json", action="store_true", help="print the raw result as JSON")
    return ap


def plan_from_args(a: argparse.Namespace) -> QueryPlan:
    if a.plan:
        with open(a.plan, encoding="utf-8") as f:
            return QueryPlan.model_validate(json.load(f))
    if a.plan_json:
        return QueryPlan.model_validate(json.loads(a.plan_json))
    p = QueryPlan(search_text=a.query or "", hard_filters=_kv(a.hard), soft_filters=_kv(a.soft), boosts=_kv(a.boost),
                  exclude=_kv(a.exclude), page=a.page)
    if a.group:
        p.profile = a.group
        p.hard_filters.setdefault("category_l1", [a.group])
    p.price.max_inr, p.price.min_inr = a.max, a.min
    if a.like:
        p.anchor = Anchor(asin=a.like)
        p.intent = "similar_to"
    if a.sort:
        p.sort = a.sort
    return p


def _cut(s, n: int) -> str:
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[: n - 1] + "…"


def render(res: dict) -> str:
    from backend.app.retrieve.rank import inr
    rows = [f"{'#':>2}  {'asin':<10}  {'title':<46}  {'price':>9}  {'rating':>11}  {'group':<14}  {'score':>6}  reasons"]
    for i, r in enumerate(res["items"], 1):
        p = r["payload"]
        price = f"₹{inr(p['price_inr'])}" if p.get("price_inr") is not None else "-"
        rating = f"{p['rating']:.1f} ({p.get('rating_count') or 0})" if p.get("rating") is not None else "-"
        star = "*" if res.get("known_item") == r["asin"] else " "
        rows.append(f"{i:>2}{star} {r['asin']:<10}  {_cut(p.get('title'), 46):<46}  {price:>9}  {rating:>11}  "
                    f"{_cut(p.get('category_l1'), 14):<14}  {r['score']:>6.3f}  {'; '.join(r['reasons'])}")
    if not res["items"]:
        rows.append("   (no results)")
    t = res["timings_ms"]
    rows.append(f"relax step {res['relax_step']}" + (f" | message: {res['message']}" if res["message"] else "")
                + (f" | known item: {res['known_item']}" if res.get("known_item") else "")
                + f" | lists {','.join(res['lists_run']) or '-'} | weights "
                + ", ".join(f"{k}={v:.2f}" for k, v in res["weights"].items()))
    rows.append("ms: " + "  ".join(f"{k}={v:.1f}" for k, v in t.items()))
    return "\n".join(rows)


def run_one(a: argparse.Namespace, plan: QueryPlan, profile: str | None) -> None:
    from backend.app.retrieve.engine import search
    stages = {}
    if getattr(a, "no_rank", False):
        stages["rank"] = False
    if getattr(a, "no_relax", False):
        stages["relax"] = False
    res = search(plan, profile=profile, stages=stages or None)
    if getattr(a, "json", False):
        out = {k: v for k, v in res.items() if k not in ("plan_used", "lists")}
        print(json.dumps(out, ensure_ascii=False, default=str, indent=1))
    else:
        print(render(res))
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = parser()
    a = ap.parse_args(argv)
    profile = a.profile
    from backend.app.retrieve.engine import warmup
    # load the payload cache, connections and (unless the plan needs no text) the encoders before timing anything
    warmup(profile, encoders=not (a.like and not a.query) and not (a.plan or a.plan_json))
    if a.plan or a.plan_json or a.query or a.like:
        run_one(a, plan_from_args(a), profile)
        return
    interactive = sys.stdin.isatty()
    if interactive:
        print("Plan JSON, plain text, or flags (e.g. -q \"blue jeans\" --group mens_clothing) per line. Ctrl+Z/Ctrl+D ends.")
    while True:
        try:
            line = input("> " if interactive else "")
        except EOFError:
            break
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            if line.startswith("{"):
                la, plan = a, QueryPlan.model_validate(json.loads(line))
            elif line.startswith("-"):
                la = ap.parse_args(shlex.split(line, posix=True))
                plan = plan_from_args(la)
            else:
                la, plan = a, QueryPlan(search_text=line)
            print(f"\n=== {line}")
            run_one(la, plan, la.profile or profile)
        except SystemExit:
            continue
        except Exception as e:  # keep the session alive
            print(f"error: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
