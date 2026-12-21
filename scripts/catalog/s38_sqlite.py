"""Step 3.8: write catalog.sqlite, the read-only file the VM uses for product detail lookups by ASIN.

Usage: python -I -X utf8 s38_sqlite.py <catalog.parquet> <catalog.sqlite>

One table, `products`, keyed by asin, with every column of catalog.parquet. List columns (colors, diet, topics and
the like) are stored as JSON text; `attrs` and `review_summary` already are JSON text. Indexes on category_l1 and
brand serve the few lookups that are not by ASIN. The file is rebuilt from scratch each run and compacted, so the
same parquet gives the same content. Run it for the full catalog and again for lite/catalog.parquet.
"""
import sys, os, json, sqlite3

import numpy as np
import pandas as pd

src, dst = sys.argv[1], sys.argv[2]
cat = pd.read_parquet(src)


def cell(v):
    if isinstance(v, np.ndarray):
        v = v.tolist()
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, float) and np.isnan(v):
        return None
    if isinstance(v, np.generic):
        return v.item()
    return v


kind = {"b": "INTEGER", "i": "INTEGER", "u": "INTEGER", "f": "REAL"}
types = {c: kind.get(cat[c].dtype.kind, "TEXT") for c in cat.columns}
if os.path.exists(dst):
    os.remove(dst)
con = sqlite3.connect(dst)
cols = ", ".join(f'"{c}" {t}' + (" PRIMARY KEY" if c == "asin" else "") for c, t in types.items())
con.execute(f"CREATE TABLE products ({cols}) WITHOUT ROWID")
marks = ", ".join("?" * len(cat.columns))
rows = ([cell(v) for v in r] for r in cat.itertuples(index=False, name=None))
con.executemany(f"INSERT INTO products VALUES ({marks})", rows)
con.execute("CREATE INDEX idx_group ON products(category_l1)")
con.execute("CREATE INDEX idx_brand ON products(brand)")
con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
con.execute("INSERT INTO meta VALUES ('source', ?), ('rows', ?)", (os.path.basename(src), str(len(cat))))
con.commit()
n = con.execute("SELECT count(*) FROM products").fetchone()[0]
con.execute("VACUUM")
con.close()
assert n == len(cat)
print(f"{dst}: {n} products, {len(cat.columns)} columns, {os.path.getsize(dst) / 1e6:.0f} MB")
