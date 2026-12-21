"""Step 2.7, part 2: fetch one 384 px image per candidate and record which images are alive.

Asks Amazon's image host for the 384 px rendition directly, so nothing is resized here.
Only m.media-amazon.com is contacted. A product whose image fails keeps its row; the status
file is what step 2.8 reads to set `has_image`. Safe to stop and start again: products already
in the status file are skipped.

Usage: python s27_images.py <candidates.parquet> <image dir> <status.tsv> [limit]
"""
import sys, os, re, time, threading, http.client, concurrent.futures
import pandas as pd

HOST, THREADS, SIZE = "m.media-amazon.com", 12, 384
R_URL = re.compile(r"^https://m\.media-amazon\.com(/images/I/[A-Za-z0-9+%-]+)(?:\._[^/]*_)?\.(?:jpg|jpeg|png|webp)$")
local = threading.local()


def fetch(path):
    for attempt in range(3):
        try:
            if not getattr(local, "conn", None):
                local.conn = http.client.HTTPSConnection(HOST, timeout=30)
            local.conn.request("GET", path, headers={"User-Agent": "cartly-catalog/0.1"})
            r = local.conn.getresponse()
            body = r.read()
            if r.status in (429, 500, 502, 503):
                time.sleep(5 * (attempt + 1))
                continue
            return r.status, r.getheader("Content-Type", ""), body
        except (OSError, http.client.HTTPException):
            local.conn = None
            time.sleep(2 * (attempt + 1))
    return 0, "", b""


def work(row):
    asin, url = row
    m = R_URL.match(url or "")
    if not m:
        return asin, "bad_url", 0
    status, ctype, body = fetch(f"{m.group(1)}._AC_UL{SIZE}_.jpg")
    if status != 200:
        return asin, f"http_{status}", 0
    if not ctype.startswith("image/") or len(body) < 1000 or body[:2] != b"\xff\xd8":
        return asin, "not_an_image", len(body)
    folder = os.path.join(image_dir, asin[-2:])
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, asin + ".jpg"), "wb") as fh:
        fh.write(body)
    return asin, "ok", len(body)


if __name__ == "__main__":
    cand_path, image_dir, status_path = sys.argv[1:4]
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
    done = set()
    if os.path.exists(status_path):
        with open(status_path, encoding="utf-8") as fh:
            done = {line.split("\t")[0] for line in fh}
    cand = pd.read_parquet(cand_path, columns=["asin", "image_url"])
    todo = [(a, u) for a, u in zip(cand.asin, cand.image_url) if a not in done][:limit]
    print(f"{len(done)} already done, {len(todo)} to fetch", flush=True)
    t0, counts, size = time.time(), {}, 0
    with open(status_path, "a", encoding="utf-8") as log, concurrent.futures.ThreadPoolExecutor(THREADS) as pool:
        for i, (asin, status, n) in enumerate(pool.map(work, todo), 1):
            log.write(f"{asin}\t{status}\t{n}\n")
            counts[status] = counts.get(status, 0) + 1
            size += n
            if i % 5000 == 0 or i == len(todo):
                log.flush()
                print(f"[{time.time() - t0:6.0f}s] {i} {counts} {size / 1e6:.0f} MB", flush=True)
