# Phase 5: how to use it

Phase 5 is the decision layer. A message goes through the rule parser and Laya (one-pass heads on the fine-tuned multilingual encoder), then the router. The router picks a path: search, refine, sort or page, similar to, a question about shown products, or a canned reply. For searches it writes the query plan that the Phase 4 engine runs.

Run every command from the project root. Run the router and its evaluations in the laptop's main Python. Only the full Laya training and evaluation scripts of steps 5.4 and 5.5 need `.venv-laya`.

## Before the first run

1. **Phase 4 is in place**: Docker Desktop running, then `python phase4/run.py up` (Qdrant with the `products` collection). See [phase4/use.md](../phase4/use.md).
2. **The Laya heads are on disk**:
   - `models/laya/heads/` (encoder, tokenizer, `heads.safetensors`, `heads_config.json`);
   - `models/onnx/laya/heads_fp32.onnx` (plus `.data`).

   On a fresh machine, copy the weights from the Hub repo `mithil77/cartly-laya` (folder `heads/`). Then rebuild the ONNX file with `python -I -X utf8 scripts/onnx/export_laya.py heads`.
3. **Settings**: `config/settings.yaml` holds Laya's settings under `laya`:
   - `agent`: which file, threads and deadline;
   - `thresholds`;
   - `ship: multilingual`.

   `config/retrieval.yaml` holds `laya_plan` (each Laya plan change, switchable) and `understand` (filter or boost for category, colour and pattern, gender).

If the heads are missing, the router still works on rules only (degradation level 2). The CLI says so in `reason`.

## Try the router

```
python -X utf8 -m backend.app.understand.router "neela kurta 500 tak" --session build/s.json
python -X utf8 -m backend.app.understand.router "only in red" --session build/s.json
python -X utf8 -m backend.app.understand.router "show more" --session build/s.json
python -X utf8 -m backend.app.understand.router "is the second one cotton?" --session build/s.json
```

- `--session` keeps the screen between calls in a JSON file. Delete the file to start over, or send "start over".
- `--no-search` prints the plan without calling the engine, so Qdrant is not needed.
- `--no-laya` routes on rules only.

The output shows:

- `kind`: search, reorder, answer_needed, canned, clarify or ask_which;
- `route` and `reason`;
- the plan;
- Laya's calibrated answers;
- chips, targets and any notice;
- the top items;
- timings per stage.

From code:

```python
from backend.app.memory.session import SessionStore
from backend.app.understand.router import route
store = SessionStore()
d = route("black running shoes under 3000", store.get("user-1"))
```

## Evaluations

| Command | What it does | Time |
|---|---|---|
| `python -I -X utf8 eval/g1.py --profile full` | Checks G1 (`eval/g1/*.yaml`) and rebuilds `data/eval/g1/g1.jsonl` with catalog match counts | ~1 min |
| `python -I -X utf8 eval/laya_heads_eval.py --split g1 --onnx models/onnx/laya/heads_fp32.onnx --temps config/laya_calibration/heads.json --name heads_shipped` | Laya targets on G1: accuracy, AUC, per language, calibration, speed | ~1 min |
| `python -I -X utf8 eval/laya_gate.py` | The bilingual gate from the saved G1 logits; writes `eval/laya_gate.md` | seconds |
| `python -X utf8 eval/router_g1.py --laya live\|heads\|en-base\|none [--lang en] [--limit 50]` | The router on G1 with live, replayed or no Laya: nDCG@10 and stage timings | ~4 min |
| `python -X utf8 eval/ablation_g1.py [--configs 5 6 7 8 ...]` | Ablation rows 5–8 and the filter-or-boost variants on G1; writes `eval/ablation_g1.md` and `data/eval/g1/eye_top10.md` | ~40 min for all configurations |
| `python -X utf8 eval/ablation_g2_laya.py` | Rows 6–8 on G2 (Laya answers cached in `data/eval/g2/laya_heads.jsonl`); updates `eval/ablation_g2.md` | ~15 min |
| `python -X utf8 -m pytest -q backend/tests` | All tests; the Qdrant ones skip themselves when it is down | ~1 min |

To time anything, pin it to two performance cores: `cmd /c "start /affinity 5 /wait /b python ..."`. Unpinned runs on this laptop swing two to three times because of the efficiency cores.

## Training builds (only to retrain)

- **Training data**: `python -I -X utf8 scripts/understand/build_laya_data.py` writes `data/laya/` in about 10 s. Rebuild it after any parser or lexicon change.
- **Full Laya fine-tuning** (step 5.4):
  - `python -I -X utf8 scripts/kaggle/s54_build.py ...` builds the kernels;
  - the Kaggle dataset is `mithilpatidar/cartly-laya-data`.
- **One-pass heads** (step 5.5, what ships):
  - `python -I -X utf8 scripts/kaggle/s55_build.py build/kaggle/s55 mithilpatidar [pilot]`, then push `build/kaggle/s55/kernel-heads`. It takes about 7 minutes on one T4.
  - Upload datasets from PowerShell with a Windows path. A `D:/` path from Git Bash breaks the upload.
- **Calibration**: `python -I -X utf8 eval/laya_calibrate.py ...` writes `config/laya_calibration/<candidate>.json`.
- **ONNX**: `python -I -X utf8 scripts/onnx/export_laya.py heads` writes `models/onnx/laya/heads_{fp32,w8}.onnx`.

G1 is never trained on, and nothing under `scripts/` reads it. A test checks this.
