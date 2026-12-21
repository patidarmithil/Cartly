"""Step 2.5: pull book candidates from Amazon Reviews 2023 without storing the dataset.

Meant to run on Kaggle (internet on, no GPU). It streams the two Books files from Hugging Face,
keeps a row only if it is wanted, and writes small gzip files:

  c_books_meta.jsonl.gz     one row per book: the best printed edition, up to PER_SUBJECT per subject
  c_books_reviews.jsonl.gz  up to MAX_REVIEWS reviews per book, gathered from all its editions

A book is a title and author pair. Editions of one book (hardcover, paperback, Kindle, audio)
are separate products in the dataset and each carries its own reviews, so they are grouped.

Usage: python s25_kaggle_pull.py [out dir] [category] [per subject]
With no arguments it reads Books and writes to the current folder, which is what the Kaggle run does.
A small category such as Gift_Cards can be named for a local smoke test; the book-only checks are
then switched off.
"""
import sys, os, re, json, gzip, heapq, time, collections, urllib.request

BASE = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/"
MIN_RATINGS = 500
MAX_REVIEWS = 20
SKIP_SUBJECTS = {"Books on CD", "Large Print", "Calendars", "Boxed Sets", "Libros en español", "Deals in Books"}
PRINT = {"Paperback", "Hardcover", "Mass Market Paperback", "Board book", "Library Binding", "School Library Binding",
         "Perfect Paperback", "Flexibound", "Spiral bound", "Loose Leaf", "Imitation Leather", "Leather Bound",
         "Bonded Leather"}
AUDIO = {"Audio CD", "MP3 CD", "Audio Cassette", "CD ROM", "Audible Audiobook"}
META_KEEP = ("parent_asin", "title", "subtitle", "average_rating", "rating_number", "features", "description",
             "store", "categories", "details")
P_ASIN = re.compile(r'"parent_asin":\s*"([^"]+)"')
R_NUM = re.compile(r'"rating_number":\s*(\d+)')
R_BRACKET = re.compile(r"\([^)]*\)|\[[^\]]*\]")
R_ISBN10 = re.compile(r"\d{9}[\dX]")

out = sys.argv[1] if len(sys.argv) > 1 else "."
cat = sys.argv[2] if len(sys.argv) > 2 else "Books"
per_subject = int(sys.argv[3]) if len(sys.argv) > 3 else 800
books_only = cat == "Books"
os.makedirs(out, exist_ok=True)


def stream(path):
    """Yield the lines of a remote file, resuming from the last whole line if the connection drops."""
    pos, total, fails = 0, None, 0
    while total is None or pos < total:
        req = urllib.request.Request(BASE + path, headers={"User-Agent": "cartly-catalog/0.1", "Range": f"bytes={pos}-"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                total = int(r.headers["Content-Range"].rsplit("/", 1)[1])
                for line in r:
                    if not line.endswith(b"\n") and pos + len(line) < total:
                        break  # cut off mid-line; ask again from the start of this line
                    pos += len(line)
                    fails = 0
                    yield line.decode("utf-8", "replace")
        except OSError as e:
            fails += 1
            if fails > 8:
                raise
            print(f"  retry {fails} at byte {pos}: {e!r}", flush=True)
            time.sleep(15 * fails)


def norm(title):
    return re.sub(r"[^a-z0-9]+", "", R_BRACKET.sub(" ", title.lower()))


def author_of(rec):
    a = rec.get("author")
    return (a.get("name") or "").strip() if isinstance(a, dict) else ""


def usable(rec):
    """True when this edition can stand for the book in the catalog."""
    cats = rec.get("categories") or []
    if not rec.get("image") or not (rec.get("description") or rec.get("features")):
        return False
    if not books_only:
        return True
    details = rec.get("details") or {}
    formats = set(details) | {(rec.get("subtitle") or "").split(" – ")[0].strip()}
    if not formats & PRINT or formats & AUDIO or "audio" in (details.get("Publisher") or "").lower():
        return False  # audiobooks carry an ISBN too; only printed editions stand for a book
    return (len(cats) > 1 and cats[0] == "Books" and cats[1] not in SKIP_SUBJECTS
            and bool(rec["author"]) and (rec.get("details") or {}).get("Language") == "English"
            and bool(R_ISBN10.fullmatch(rec["parent_asin"])))  # an ISBN-10 opens the same book on amazon.in


log, t0 = {}, time.time()
editions = collections.defaultdict(list)  # (title, author) -> ASINs of every edition seen
best = {}                                 # (title, author) -> (score, record) of the best usable edition
authors = collections.defaultdict(set)    # title -> named authors, to place editions that list no author
n = rated = 0
for line in stream(f"meta_categories/meta_{cat}.jsonl"):
    n += 1
    r = R_NUM.search(line)
    if not r or int(r.group(1)) < MIN_RATINGS:
        continue
    raw = json.loads(line)
    title = norm(raw.get("title") or "")
    if len(title) < 3 or not raw.get("parent_asin"):
        continue
    rated += 1
    rec = {k: raw.get(k) for k in META_KEEP}
    rec["author"] = author_of(raw)
    imgs = raw.get("images") or []
    rec["image"] = next((i.get("hi_res") or i.get("large") for i in imgs if i.get("hi_res") or i.get("large")), None)
    key = (title, norm(rec["author"]))
    editions[key].append(rec["parent_asin"])
    if key[1]:
        authors[title].add(key[1])
    if usable(rec):
        score = (bool(rec["description"]), rec["rating_number"], len(str(rec["description"])))
        if key not in best or score > best[key][0]:
            best[key] = (score, rec)
log["meta"] = {"lines": n, "with_min_ratings": rated, "books_with_usable_edition": len(best)}
print(f"[{time.time() - t0:7.0f}s] meta: {log['meta']}", flush=True)

by_subject = collections.defaultdict(list)
for key, (score, rec) in best.items():
    cats = rec["categories"] or []
    by_subject[cats[1] if len(cats) > 1 else "none"].append((rec["rating_number"], key))
chosen = {}  # (title, author) -> record
for subject, rows in by_subject.items():
    for _, key in heapq.nlargest(per_subject, rows):
        chosen[key] = best[key][1]
log["subjects"] = {s: min(len(r), per_subject) for s, r in sorted(by_subject.items())}

owner = {}  # edition ASIN -> ASIN of the chosen edition of the same book
for key, rec in chosen.items():
    for asin in editions[key]:
        owner[asin] = rec["parent_asin"]
    if len(authors[key[0]]) == 1:  # editions with no author listed, when the title has one known author
        for asin in editions.get((key[0], ""), ()):
            owner[asin] = rec["parent_asin"]
with gzip.open(os.path.join(out, "c_books_meta.jsonl.gz"), "wt", encoding="utf-8") as fh:
    for rec in sorted(chosen.values(), key=lambda r: -r["rating_number"]):
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
log["chosen"] = {"books": len(chosen), "edition_asins": len(owner)}
print(f"[{time.time() - t0:7.0f}s] chosen: {log['chosen']}", flush=True)
del editions, best, authors, by_subject

top = collections.defaultdict(list)  # chosen ASIN -> heap of (helpful votes, length, serial, review)
n = 0
for line in stream(f"review_categories/{cat}.jsonl"):
    n += 1
    m = P_ASIN.search(line)
    book = owner.get(m.group(1)) if m else None
    if not book:
        continue
    rv = json.loads(line)
    text = (rv.get("text") or "").strip()
    if len(text) < 40:
        continue
    item = (rv.get("helpful_vote") or 0, min(len(text), 2000), n,
            {"parent_asin": book, "edition_asin": rv.get("parent_asin"), "rating": rv.get("rating"),
             "title": rv.get("title"), "text": text[:2000], "helpful_vote": rv.get("helpful_vote"),
             "verified": rv.get("verified_purchase"), "timestamp": rv.get("timestamp")})
    h = top[book]
    heapq.heappush(h, item) if len(h) < MAX_REVIEWS else heapq.heappushpop(h, item)
kept = 0
with gzip.open(os.path.join(out, "c_books_reviews.jsonl.gz"), "wt", encoding="utf-8") as fh:
    for book, h in top.items():
        for item in sorted(h, reverse=True):
            fh.write(json.dumps(item[3], ensure_ascii=False) + "\n")
            kept += 1
log["reviews"] = {"lines": n, "books_with_reviews": len(top), "reviews": kept}
print(f"[{time.time() - t0:7.0f}s] reviews: {log['reviews']}", flush=True)

with open(os.path.join(out, "c_pull_log.json"), "w", encoding="utf-8") as fh:
    json.dump(log, fh, indent=1)
