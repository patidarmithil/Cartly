# Local demo page

One page over the real backend: type a sentence, see the filters it became, the products, the note and the timings.
Built before Phase 10 to see the whole thing working on the laptop. The server is now the Phase 7 API; the page
uses only `POST /turn` so far (upload, history, feedback and "more like this" are API routes it does not call yet).

## Run

1. Start Docker Desktop, then Qdrant: `python phase4/run.py up`
2. Start the server: `python -X utf8 -m uvicorn backend.app.api.server:app --port 8000`
3. Wait for `warm-up done` in the server output (about 90 s: Laya, the encoders and the payload cache load once).
4. Open http://127.0.0.1:8000

Qwen is optional. Without it the note shows the code-built headline and a small "writer offline" line.

## Files

| File | What it does |
|------|--------------|
| `backend/app/api/server.py` | `POST /turn` streams `session`, `status`, `filters`, `cards`, `note`, `suggestions`, `done`, `error` events; serves this folder |
| `frontend/index.html` | The page: home, then results with filter chips, refinement trail, note, cards with match reasons, follow-up chips and a timing strip |

Left out on purpose: detail sheet, compare tray, voice, image drop, saved searches.
