"""G2 step 3: join the five query batches written by the query writers into data/eval/g2/g2.jsonl.

Checks that each queries_<b>.jsonl lines up with facts_<b>.jsonl and adds the source group (category_l1).

    python -I -X utf8 eval/g2/merge.py
"""

import json
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "data" / "eval" / "g2"


def read(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    rows = []
    for b in range(5):
        facts, queries = read(D / f"facts_{b}.jsonl"), read(D / f"queries_{b}.jsonl")
        assert [x["asin"] for x in facts] == [x["asin"] for x in queries], f"batch {b} out of order"
        for f, q in zip(facts, queries):
            assert q["query"].strip(), f"empty query for {q['asin']}"
            rows.append({**q, "category_l1": f["category_l1"]})
    with open(D / "g2.jsonl", "w", encoding="utf-8") as o:
        for r in rows:
            o.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "queries,", len({r["asin"] for r in rows}), "distinct products")


if __name__ == "__main__":
    main()
