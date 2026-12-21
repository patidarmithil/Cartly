# Phase 5 handoff: steps 5.4 to 5.8

This is the brief for finishing Phase 5 of Cartly (the decision layer). Steps 5.1, 5.2 and 5.3 are done. What is left: fine-tune Laya (5.4), calibrate and export it (5.5), run the bilingual gate (5.6), build the router and session state (5.7), then measure everything on G1 and fill ablation rows 6 and 7 (5.8).

Read this whole file before you start. Then read, in this order: `progress.md` sections "Now", "Phase 5 steps", "Laya pin", "Step 5.1 results", "Step 5.2 results", "Step 5.3 results", "Environment notes"; then `docs/05-laya-decision-layer.md` (whole file), `docs/01-architecture.md` section "Routing", `docs/09-evaluation-and-phases.md` sections "Targets", "The ablation table", "Gates"; and `docs/12-guardrails.md` section "Degradation levels". Those files are the source of truth. If this file and those docs disagree, the docs win, and you say so in your report.

---

## 1. Ground rules

### About the user and the project

- Solo developer in India. **Budget is ₹0.** Free tiers only: Kaggle (2×T4, about 30 GPU hours a week, resets weekly), Hugging Face Hub (private repos), the laptop.
- The laptop has **no GPU**. All training runs on Kaggle. The laptop runs evaluation, ONNX, the router and Qdrant (Docker).
- **Latency comes first.** The final target machine is a 2-core ARM VM with 12 GB RAM (Oracle, not provisioned yet; Phase 1). Every choice that costs speed must say so.
- The roadmap is ordered phases with exit conditions. **Never write calendar plans or deadlines.** Record the date a step finished, as progress.md already does.

### How to work in this repository

- Windows 11, PowerShell is primary, Git Bash is also available. The console is cp1252: run Python as `python -I -X utf8 <script>`, or printing `₹` or Devanagari crashes.
- Run `kaggle kernels output` with `PYTHONUTF8=1` set.
- Long jobs: start them detached (`Start-Process` with a log file) and poll the log. Jobs started as chat background commands were killed twice before.
- Qdrant: `python phase4/run.py up` / `down`. The 7 engine tests and any search need it running.
- Tests: `python -m pytest backend/tests -q`. All 160 pass today with Qdrant up. Keep it that way; add tests for every new module.
- Git: branch `master`, no remote. Commit after each finished step, message in the existing style ("Add the Laya router (Phase 5, step 5.7)"). Never commit `data/`, `models/`, `build/` (they are git-ignored). Never push anywhere.
- Kaggle lessons from Phase 3 (they cost real quota):
  - One kernel slug per run that may overlap. The CLI only downloads the latest version's output.
  - Kernel source must be under 1 MB. Put data in a Kaggle dataset, not in the script.
  - **Pilot every GPU job first** on a few hundred items. Both Phase 3 pilots found faults that a full run would have spread.
  - Give every long kernel a time budget and make it save output as it goes, so a run cut by the quota keeps what it made.
- The Kaggle account is `mithilpatidar`. The Hub artifacts dataset is `mithil77/cartly-artifacts` (private). Check `huggingface-cli whoami` before any upload; if not logged in, ask the user to log in. Do not handle tokens yourself.

### Hard rules about the test sets

- **G1 (`eval/g1/*.yaml` → `data/eval/g1/g1.jsonl`) is the judge. It is never trained on.** Nothing under `scripts/` may read it. `backend/tests/test_g1.py` checks this; keep that test.
- Never copy a G1 message, or a close paraphrase, into training data. The G1 build fails on exact overlap; near-copies are your responsibility.
- Thresholds, temperatures and any other tuned number are fitted on `calib` / `dev` from `data/laya/`, **never on G1**. G1 only reports.
- You may look at G1 errors to find *kinds* of mistakes (for example "refine after a sort is read as new_search"). If you then change the training data because of G1 errors, that is a **G1-informed round**. Allow at most **two** such rounds in all of Phase 5, and log each one in progress.md with what changed and the G1 number before and after. Say in the results that G1 numbers after such a round are somewhat optimistic.
- G2 (`data/eval/g2/`) and `holdout_asins.json`: training data must keep leaving out hold-out products. The generator already does.

### When to stop and ask the user

Ask before going on when:
- A Kaggle run would need more than about 8 GPU hours, or the week's quota is not enough for the plan.
- A gate result falls in a "your call" band (listed per step below).
- You want to change a target in docs/09 or a rule in docs/05.
- The book budget decision (section 7) is reached and the user has not decided.
- Anything needs a login, an account or money.

---

## 2. Where things stand (what you inherit)

### Built and working

| Part | Where | Notes |
|---|---|---|
| Laya pin | `config/settings.yaml` → `laya` | `laya==0.4.10`; English `convaiinnovations/laya` at `55cf4c4e…`, multilingual `convaiinnovations/laya-multilingual` at `e4e9ddf2…` (full SHAs in the file) |
| Question pack and label spec | `backend/app/understand/questions.py` | `QUESTIONS`, `ALWAYS`, `pack(category_found)`. Changing an option description means re-training |
| Laya state | `backend/app/understand/state.py` | `build(message, rule_parse, context)` → `{"message", "found", "context"}`. Context keys: `has_results`, `last_query`, `focus_product`, `has_image`, `last_intent`. Same function for training and run time |
| Rule parser | `backend/app/understand/rules.py` (`parse`), `lexicon.py`, `text.py`, `config/lexicon.yaml`, `data/catalog/lexicon.json` | About 1 ms a message. `RuleParse` fields include `type`, `group`, `groups`, `brands`, `brands_soft`, `brands_compared`, `logo_brands`, `authors`, `colours`, `colour_families`, `patterns`, `materials`, `occasions`, `gender`, `diet`, `price_min`, `price_max`, `price_guess`, `exclude`, `sort`, `command`, `command_only`, `named_product`, `slots`, `search_text` |
| Planner | `backend/app/understand/planner.py` | `to_plan(rule_parse, profile, modes)` → `QueryPlan`. Modes from `config/retrieval.yaml` → `understand` (category, look, gender: `boost` or `filter`) |
| Query plan | `backend/app/retrieve/plan.py` | `QueryPlan`: `intent`, `search_text`, `hard_filters`, `soft_filters`, `boosts`, `exclude`, `profile`, `price` (`max_inr`, `min_inr`), `anchor` (`asin`, `use`), `weights` (`img`, `txt`, `sparse`; None means take from profile), `sort`, `page`, `slots` |
| Search engine | `backend/app/retrieve/engine.py`, `search.py`, `rank.py`, `relax.py`, `profiles.py` | Hybrid search, fusion, ranker, variety, relaxation, match reasons. 12–33 ms without encoding |
| Encoders | `backend/app/retrieve/encoders.py` | ONNX: text w8 (~185 ms), SigLIP2 text fp32 (~72 ms) at 2 threads |
| Training data | `data/laya/{train,calib,dev,dev_unseen}.jsonl`, `report.json`, `check_sample.jsonl` | Built by `scripts/understand/build_laya_data.py` (seed 52, ~10 s) |
| G1 | `eval/g1/*.yaml` → `eval/g1.py` → `data/eval/g1/g1.jsonl`, `report.json` | `grade(product, rel)` → 0/1/2, `hard_ok(product, rel)` |
| Ablation on G2 | `eval/ablation.py`, `eval/ablation_g2.md`, `data/eval/ablation_g2.json` | Rows 1–5, 5p, 8 |
| Parser on G2 | `eval/rules_g2.py`, `eval/rules_filters_g2.py` | |
| Empty packages | `backend/app/api/`, `backend/app/memory/` | Router goes in `understand/`, session state in `memory/` |

### Training row format (`data/laya/*.jsonl`)

```json
{"id": "l52-00000", "split": "train", "builder": "ns_detail", "tid": "ns_detail|wrap:hi6", "lang": "hi",
 "intent": "new_search", "asin": "B076MZWWW7", "parser_group": "digital",
 "state": {"message": "acche se total security 2500 se upar ek rupaya bhi nahi dikhao",
           "found": {"category": "total security", "budget": "max 2500"}},
 "questions": { ...the pack for this row, same as questions.pack()... },
 "expected": {"intent": "new_search", "reference": "none", "brand_role": "no_brand", "visual_intent": false,
              "needs_explanation": false, "budget_strictness": 3, "specificity": 1, "category_l1": "digital"}}
```

`{state, questions, expected}` is the shape `laya.train.finetune` reads. The other keys are ours. `specificity` is only on new_search and refine rows; `category_l1` only on some rows (see progress "Step 5.2 results").

Set sizes: train 3,281 rows, calib 303, dev 253, dev_unseen 563 (dev_unseen uses 12% of phrase families that train never sees). 30,586 decisions in all. 1,149 Hinglish rows.

### G1 row format (`data/eval/g1/g1.jsonl`)

```json
{"id": "g1-014", "part": "a_fashion", "lang": "en", "case": "follow-up refine", "message": "only yellow ones",
 "context": {"has_results": true, "last_query": "cotton kurti for women", "last_intent": "new_search"},
 "expected": {"intent": "refine", "reference": "none", "brand_role": "no_brand", "visual_intent": true,
              "needs_explanation": false, "budget_strictness": 0, "category_l1": "womens_clothing", "specificity": 2},
 "rel": {"g": ["womens_clothing"], "t": ["kurti|kurta"], "color": ["yellow"]},
 "catalog_matches": {"hard": 142, "full": 142}}
```

Some rows also have `absent: 1`, `eye: 1`, `note`. 411 rows: 270 English, 141 Hinglish; 328 have `rel`.

**Small classes in G1:** brand_role compared_against has 14 rows and logo_or_print_on_item 10; reference uploaded_image 4, named_product 5. Per-class accuracy on those is noisy. Report counts next to every per-class number.

### Not installed on the laptop

`laya` is **not** installed in the laptop's main Python (`import laya` fails). Step 5.2 checked rows with it in a separate environment. Install it in a virtual environment for this phase: `python -m venv .venv-laya` then `pip install "laya[onnx]==0.4.10"` (add `.venv-laya/` to `.gitignore`). Check that torch from that install does not break the encoders (transformers 5.19.0, onnxruntime 1.31.0 are in use).

---

## 3. Targets you are measured against

From docs/05 and docs/09. These decide whether Phase 5 is done.

| What | Metric | Target | Measured on |
|---|---|---|---|
| `intent` | accuracy | ≥ 90% | G1 |
| `reference` | accuracy | ≥ 88% | G1 |
| `brand_role` | accuracy | ≥ 85% | G1 |
| `visual_intent`, `needs_explanation` | ROC AUC | ≥ 0.90 | G1 |
| Calibration | among answers with confidence near 0.8, share correct | 75–85% | G1 (report), fitted on calib |
| Laya speed | one decision pass | ≤ 600 ms on the VM | laptop now (VM in Phase 1) |
| Bilingual gate | multilingual within 5 points of English on English G1 | see 5.6 | G1 English rows |
| Ranking | nDCG@10 | ≥ 0.70 | G1 |
| | hard constraints satisfied in top 10 | ≥ 95% | G1 |
| | queries returning nothing | 0% | G1 |
| | nDCG@10 in weakest group | ≥ 0.60 | G1 |

`budget_strictness`, `specificity` and `category_l1` have no docs target. Report them anyway: accuracy and mean absolute error for the two scores, accuracy for `category_l1`. docs/05 says to check `category_l1` on its own because it has 19 options (near the ~20 limit); if it is weak, split it (see 5.4 decisions).

**Phase 5 exit condition:** Laya targets met on G1, bilingual decision made, ablation rows 6–7 filled in. The ranking targets are Phase 8's to meet; in Phase 5 you measure and report them.

---

## 4. Step 5.4: fine-tune both Laya checkpoints

### Goal

Three trained candidates, scored on dev, dev_unseen and G1:

| Candidate | Start from | Why |
|---|---|---|
| `en-base` | `convaiinnovations/laya` at the pinned SHA (ModernBERT-large, ~421M) | The English checkpoint docs/05 plans |
| `en-typed` | the same repo's `typed-decisions/` subfolder at the pinned SHA (ModernBERT-large already tuned on typed decisions, `max_len` 1024, head 256) | Found in 5.2; may start closer to our task. Try it only if quota allows after `en-base` |
| `ml-base` | `convaiinnovations/laya-multilingual` at the pinned SHA (mmBERT-base, ~322M) | The bilingual candidate for the gate |

### Before any GPU time

1. **Re-read the package.** `pip download laya==0.4.10 --no-deps` into a fresh empty folder under the scratchpad, open the wheel, and read: the README, the changelog or release notes, `laya/train.py` (`finetune`, `to_internal`, `target_from_expected`, `make_item`), `laya/revisions.py`, the agent classes (`Agent` or equivalent, `ONNXAgent`) and `notebooks/laya_finetune_typed_decisions_2xT4_kaggle.ipynb`. Write down the real function names, arguments, defaults (learning rate, epochs, batch size, max length, head size), the output folder layout and how temperature or calibration is handled, if at all. Use the real API from here on; the snippets in this file and docs/05 are shapes, not tested code.
2. **Check whether a newer `laya` release fixes something we need.** The project ships fast. Do not upgrade the pin on your own: if a newer version matters, tell the user why and let them decide. Changing the pin means re-checking rows with the new version.
3. **Local smoke test on CPU** (in `.venv-laya`): load each base checkpoint at its pinned revision, run `predict` on 5 dev rows, and run the training entry point for a handful of steps on 20 rows. This catches format errors without spending GPU quota. It will be slow; that is fine.
4. **Upload the data as a private Kaggle dataset**, for example `mithilpatidar/cartly-laya-data`: `train.jsonl`, `calib.jsonl`, `dev.jsonl`, `dev_unseen.jsonl`, `report.json`. Do **not** upload G1. Write the dataset metadata file in `build/kaggle/`.

### Kernel design

Write `scripts/kaggle/s54_laya_train_template.py` and a builder `scripts/kaggle/s54_build.py`, following the existing `s3x_build.py` / `s3x_template.py` pattern (read `s39_build.py` and `s39_pack_read_template.py` first and copy their structure: config at the top, time budget, output saved as it goes, kernel metadata written by the builder).

The kernel:
- installs `laya[...]==0.4.10` exactly;
- loads the base checkpoint with `revision=<pinned sha>`;
- trains on `train.jsonl` with both T4s, following the package notebook's settings unless the notes from step 1 say otherwise;
- after every epoch: saves the checkpoint to `/kaggle/working/<run>/epoch_<n>/`, scores `dev` and `dev_unseen` (per-question accuracy, AUC for the two noul questions, MAE for the two scores) and appends one JSON line to `/kaggle/working/<run>/log.jsonl`;
- stops cleanly when a time budget (`TRAIN_BUDGET_S`) runs out, keeping the last finished epoch;
- writes raw predictions (probabilities for every option, every question) for `calib`, `dev` and `dev_unseen` of the best epoch to `preds_<split>.jsonl`, so calibration can be done on the laptop without the GPU.

One kernel slug per candidate: `cartly-s54-en-base`, `cartly-s54-ml-base`, `cartly-s54-en-typed`.

### Order of runs and quota

| Run | What | Expected cost |
|---|---|---|
| Pilot | `ml-base` (smaller, cheaper), 300 train rows, 1 epoch, full eval | about 0.3 GPU h |
| Check the pilot | log has numbers, checkpoint loads on the laptop, preds files exist and look sane | — |
| `en-base` | full train, 4 epochs (the card: about 4–5 h for 4 epochs over ~30k questions) | 4–5 GPU h |
| `ml-base` | full train, 4 epochs | about 2–3 GPU h (faster model) |
| `en-typed` | only if quota is left that week | 4–5 GPU h |

Check the remaining weekly quota before each run (the Kaggle web page shows it; ask the user if you cannot read it). If the quota cannot cover a run, stop and tell the user rather than starting a run that will be cut.

### Pick the epoch

Choose each candidate's epoch by **dev** intent accuracy, ties broken by mean accuracy over the three choice questions. Never by G1. Keep the chosen checkpoint and delete the others from the laptop once it is uploaded.

### Store the weights

Copy the chosen checkpoints to the laptop under `models/laya/<candidate>/` (git-ignored) and to the Hub. A private model repo (for example `mithil77/cartly-laya`) with one folder per candidate is cleaner than the artifacts dataset; ask the user which they prefer before creating a repo. Record the Hub commit SHA in progress.md.

### Score on G1

Write `eval/laya_g1.py`:

```
python -I -X utf8 eval/laya_g1.py --model models/laya/en-base [--split g1|dev|dev_unseen|calib] [--onnx] [--temps path]
```

For each row: build the state the same way the router will (for G1: `rules.parse(message)` then `state.build(message, parse, context)`; for data/laya rows the state is already in the row, but rebuild it too and assert they match, which proves the router path equals training), ask `questions.pack(category_found=bool(parse.type))`, compare with `expected`.

Output `data/eval/laya/<candidate>_<split>.json` with:
- per question: accuracy (choice), AUC (noul), accuracy and MAE (score), with row counts;
- per question per language (en / hi);
- confusion matrices for `intent`, `reference`, `brand_role`, `category_l1`;
- reliability table: 10 confidence bins, count, mean confidence, share correct; plus expected calibration error (ECE);
- timing: median and p95 ms per row on the laptop at 2 threads (`torch.set_num_threads(2)` or the ONNX session option);
- the 30 worst G1 misses (message, expected, predicted, confidence), for error analysis.

Add a short `eval/laya_g1.md` writer like `eval/ablation_g2.md`.

Only rows where a label exists count for that question (`specificity` only on new_search/refine; `category_l1` only when the pack asks it and the label is present).

### What to do with the results

| Result | Meaning | Action |
|---|---|---|
| dev and dev_unseen intent within 5 points of each other, G1 ≥ targets | Good | Go on to 5.5 |
| dev high (≥ 95%), dev_unseen more than 5 points lower | The model learned templates, not language | Add phrase families to `build_laya_data.py` (new wordings per builder, not new labels), rebuild, retrain. Not a G1-informed round unless G1 errors guided you |
| dev and dev_unseen both fine, G1 more than 5 points lower | Real messages differ from the synthetic ones | Error analysis on G1 by kind (see the confusion matrix). Fix the generator for those kinds. This **is** a G1-informed round; log it. If two rounds do not close it, tell the user and propose model-written messages (Qwen on Kaggle, as docs/03 planned) or more hand-written ones |
| `refine` and `new_search` confused | Known risk (docs/05) | Check the near-miss rules in the generator docstring and the option texts in `questions.py`. Context matters: refine needs `has_results`. The router's safe variant (section 6) limits the damage |
| `brand_role` under 85% | Usually logo vs made_by, or compared vs made_by | Check the parser's `found.brand` on the misses: Laya sees one brand line, not the role the parser guessed. Add contrastive pairs (same brand, different role) |
| `category_l1` under about 80% | 19 options is at the edge | Split into two questions as docs/05 says: a super-group of five (fashion, electronics, home and living, media and grocery, other), then the group inside it. That changes `questions.py` and the data: retrain |
| noul AUC under 0.90 | | Check label noise first (read 30 misses). Then more varied examples |
| One candidate clearly fails everything | Training problem (learning rate, max length, labels) | Read the log, compare with the notebook defaults, fix, rerun the pilot first |
| `en-typed` beats `en-base` by ≥ 1 point on dev intent | | Use `en-typed` as the English candidate from here on, and say so |

Record the step in progress.md as "Step 5.4 results" (sections are described in section 9).

---

## 5. Step 5.5: calibrate, choose thresholds, export to ONNX

### Calibration

Laya's shipped probabilities are over-confident (the card says so). Fit **one temperature per question type** (choice, score, noul) on the `calib` split's raw predictions, as docs/05 step 5 says.

Algorithm:
- For a choice or score question with logits `z` over options and true option `y`: calibrated probability `softmax(z / T)`. Find `T` that minimises negative log-likelihood over all calib decisions of that type (a 1-D search over `T` in [0.5, 10], or LBFGS on `log T`).
- For a noul question with logit `z` (or probability `p`, logit = `log(p / (1 - p))`): calibrated `sigmoid(z / T)`, same NLL fit.
- If the package exposes probabilities only, take `log p` as logits; softmax over `log p / T` is the same thing.
- If calib has too few decisions of one type to fit well (fewer than about 150), fit on calib + dev together and say so.

Check: ECE before and after on calib, dev and G1, and the 0.8 bin (confidences 0.75–0.85) share correct on G1. Target 75–85%.

If one temperature per type is not enough (one question stays clearly off while others are fine), fit one per question instead, and say so. Do not use G1 to fit anything.

Write the temperatures to `config/laya_calibration.json` (committed): `{"candidate": ..., "checkpoint_sha": ..., "temperatures": {"choice": T, "score": T, "noul": T}, "fitted_on": "calib", "ece": {...}}`.

### Thresholds for routing

docs/05 has placeholder cut-offs on `intent` confidence: ≥ 0.75 follow the route, 0.45–0.75 safe variant, < 0.45 slow path. Set them from calibrated `calib` + `dev` predictions (not G1):

- For each candidate cut-off `t` in 0.30–0.95 (step 0.05), compute: share of turns routed as is, share of those that are wrong (routing error), share sent to the safe variant, share sent to the slow path.
- Pick the high cut-off at the point where routing error stops falling meaningfully (the knee; under about 1 point gained per 0.05), and the low cut-off where below it the top intent is right less than about half the time.
- Write both into `config/settings.yaml` → `laya.thresholds` with a comment saying how they were found. Plot or tabulate the sweep in progress.md.

The same calibrated confidence sets two more cut-offs the router needs: when Laya's `category_l1` overrides the parser (docs/05: "where Laya's `category_l1` disagrees above the confidence cut-off, Laya wins"), and when `brand_role` is trusted over the parser's guess. Choose each where accuracy above the cut-off is at least 90% on calib + dev.

### ONNX export

- Use the package's ONNX path (`laya[onnx]`, `ONNXAgent`) if it exports what we need; follow its docs from step 5.4's notes. If it does not exist for a fine-tuned checkpoint, export with `torch.onnx.export` the same way `scripts/onnx/export_encoders.py` does the encoders (read that script first and copy its pattern). Put the export script at `scripts/onnx/export_laya.py`, files in `models/onnx/laya/` (git-ignored).
- Check the ONNX copy gives the same answers as torch on all dev rows (top option identical on ≥ 99.5% of decisions, max probability difference under 0.01).
- **8-bit copy:** quantize weight-only 8-bit like `scripts/onnx/quantize_encoders.py` does (the encoders used MatMulNBits w8; dynamic int8 hurt them badly, so treat it with suspicion). Keep 8-bit only if every target question loses **less than one point** on dev and on G1 (docs/05 step 7). If it loses more, keep fp32.
- Re-fit temperatures on the copy you keep if its raw outputs moved.

### Speed on the laptop

Time one full decision pass (all questions of `pack()`, one state) at **2 threads**, batch 1, quiet laptop, 200 dev rows: median and p95, for torch, ONNX fp32 and ONNX 8-bit, for each candidate. Include the tokenizer. Report alongside resident memory.

| Laptop median at 2 threads | Meaning | Action |
|---|---|---|
| ≤ 300 ms | Probably fine on the VM | Note it; VM measure stays in Phase 1 |
| 300–600 ms | Risky on 2 ARM cores | Note it as a risk; try the cheaper options below and report what each saves |
| > 600 ms | Will likely miss the VM gate | Tell the user. Options from docs/05 in order: 8-bit weights, a shorter state, fewer always-on questions (ask `budget_strictness` only when the parser found a price word, `specificity` only on searches), start the search speculatively as new_search while Laya runs |

Do not drop a question from the pack on your own to save time; propose it with the measured saving.

Record as "Step 5.5 results".

---

## 6. Step 5.6: the bilingual gate

docs/05 and docs/09 define it. Do it exactly:

1. Score `en` (the chosen English candidate) and `ml-base` on **G1 English rows only** (270). Use calibrated outputs from the precision each will ship at.
2. Gap = English intent accuracy minus multilingual intent accuracy, in points. Also report the gap for reference and brand_role.
3. Decide:

| Gap on English rows | Decision |
|---|---|
| ≤ 5 points | **Ship bilingual** (`ml-base`). It is also faster |
| 5–10 points | One round of fixes for the multilingual model (more data for its weak intents, longer training), retrain, re-test once. Then apply this table again without another fix round |
| > 10 points | **Ship English only.** Hinglish becomes a future item |

4. Also check end-to-end: G1 nDCG@10 on English searches with each model's plan (needs 5.7's router; run this part after 5.7) must not fall by more than 5% relative with the multilingual model. If it does, English only.
5. Score Hinglish rows (141) separately for both models. This decides whether Hinglish is advertised, not the gate. The rule parser already handles Hinglish words; English Laya on Hinglish will be weak, and that is expected.

If the result is close to a boundary (within 1 point of 5 or 10), say so and let the user confirm. Write the decision to `config/settings.yaml` → `laya.ship` (`english` or `multilingual`) and to progress.md "Decisions log".

Record as "Step 5.6 results" (the end-to-end part can be filled in after 5.7).

---

## 7. Step 5.7: router and session state

### Files

| File | Holds |
|---|---|
| `backend/app/understand/laya_agent.py` | Loads the shipped checkpoint (ONNX if present, else torch; fall back cleanly, like `encoders.py` does), applies temperatures, warm-up call at start-up, decision cache, a deadline per call |
| `backend/app/understand/router.py` | `route(message, session, uploaded_image=None) -> Decision`: rules, Laya, the routing table, the plan |
| `backend/app/memory/session.py` | In-process session store |
| `backend/tests/test_router.py`, `test_session.py` | Unit tests with a fake Laya (fixed answers) so they run without the model; a few tests with the real model, skipped if it is not on disk |

No HTTP endpoint here: `/turn` and server-sent events are Phase 7. The router is a plain function the API will call later. A CLI is welcome (`python -X utf8 -m backend.app.understand.router "neela kurta 500 tak"`, with a `--session` file for follow-ups) so the user can try it.

### Session state

One `Session` per conversation, held in API process memory (docs/01: "follow-ups must not wait on a remote database"). Keep it small and serialisable (pydantic):

- `id`, `updated_at`
- `last_plan` (`QueryPlan`), `last_query` (the search text a person would recognise), `last_intent`
- `shown` (ordered list of ASINs on screen, the top 12 or more), `result_ids` (the full ranked set, for paging), `page`
- `focus_asin` (the product open or last referred to), `focus_title` (short title for the Laya state)
- `image_vec` (uploaded photo's SigLIP2 vector, if any) and `has_image`
- `turns` (count), maybe the last few messages for Phase 7

Store: a dict with LRU eviction (a cap such as 2,000 sessions) and a TTL (such as 2 hours). Thread-safe (a lock). Persistence to Supabase is Phase 7; do not build it.

`session.context()` returns exactly the `state.CONTEXT_KEYS` dict: `has_results`, `last_query`, `focus_product` (= `focus_title`), `has_image`, `last_intent`. This is the only way context reaches Laya, so training and run time match.

### The routing algorithm

```
route(message, session, uploaded_image):
    p = rules.parse(message, profile)

    # 1. Shortcuts that skip Laya (docs/05)
    if p.command_only:                      -> SORT_OR_PAGE from the phrase list
    if off-topic blocklist matches:         -> OUT_OF_SCOPE canned redirect

    # 2. Laya
    st = state.build(message, p, session.context())
    qs = questions.pack(category_found=bool(p.type))
    ans = laya.predict(st, qs)  (cached by normalised message + hash of state; deadline; on timeout or
                                 error -> rules-only route, degradation level 2 in docs/12)

    # 3. Confidence on intent (thresholds from 5.5)
    top, conf = ans.intent
    if conf >= HIGH:   route = top
    elif conf >= LOW:  route = top, but safe variant: if top is refine/similar_to, run as new_search with the
                       old filters kept as soft filters (docs/05)
    else:              route = SLOW_PATH: in Phase 5, a stub that returns "clarify" with chips; the Qwen
                       rewrite is Phase 6. Leave a clear hook for it

    # 4. Paths (docs/01 "Routing")
    new_search      plan = planner.to_plan(p) then apply_laya(plan, p, ans); search; store results
    refine          plan = merge(session.last_plan, planner.to_plan(p)); apply_laya; search
    sort_or_page    reorder or page session.result_ids; no search unless the set is empty
    similar_to      anchor = resolve_reference(ans.reference, p, session, uploaded_image); plan with anchor;
                    the message's new constraints apply on top ("like the second one but blue")
    product_question / compare
                    resolve the products (focus, ordinal, or all shown); return a Decision that carries their
                    ASINs and the question. Phase 6 writes the answer; here only the facts handoff
    chitchat        canned reply chosen by code (a small table), never free text
    out_of_scope    fixed polite redirect
    specificity == 0 on a search
                    still return a broad result, plus 3–4 clarifying chips from the category profile
    reference is one_shown_product but no focus and no ordinal
                    ask which one (Decision kind "ask_which")
```

`Decision` should carry: `kind` (search, reorder, answer_needed, canned, clarify, ask_which), the `QueryPlan` if any, the target ASINs if any, the chips if any, the raw Laya answers with calibrated confidences, the route taken and why (for logging and eval), and timings per stage (rules, Laya, search).

### apply_laya: how Laya's answers change the plan

This is ablation row 7 ("+ Laya plan: dynamic weights, brand role"). Start from the planner's plan (row 6) and change only what each answer is about:

- **brand_role** (when its confidence is above its cut-off; otherwise keep the parser's guess):
  - `made_by_brand`: the mentioned brands become a hard `brand_key` filter (move them from `boosts` if the parser put them there as weak brands).
  - `logo_or_print_on_item`: remove the brand from `hard_filters`; boost `logo_brands` and the image-text field, keep `brand_key` as a light boost. Search text keeps "<brand> logo print" style wording (see docs/01 worked example).
  - `compared_against`: remove the brand filter; add it to `exclude` (`brand_key`); default sort stays relevance. docs/11's "below that brand's median price" rule is not built yet (open point from 5.1): add it if simple (median price of that brand within the group from the catalog lexicon or SQLite, set `price.max_inr` softly), otherwise leave it as an open point.
  - `no_brand`: if the parser found a brand anyway (it misreads words like "won", "wow" as brands), drop that brand filter.
- **visual_intent** (calibrated probability): raise the image weight when the profile allows images. Suggested rule, to be checked in 5.8: `img = base_img + 0.25 * (p - 0.5) * 2`, clipped to [0, 0.6], then renormalise `img + txt + sparse = 1`. For profiles whose image role is `minimal` (books, grocery, digital and similar), ignore it: image weight stays 0. Read `backend/app/retrieve/profiles.py` and `config/category_profiles.yaml` for the base weights and image roles.
- **budget_strictness**: 3 strict: price is a hard limit and relaxation must not widen price. 2 stated: hard limit, relaxation may widen it as a last step and say so. 1 loose: price becomes a ranker preference (price fit), not a filter; if the parser read only a word like "cheap", sort stays relevance and price fit prefers the lower band. 0: no price filter even if the parser guessed one from a bare number (`slots.price_guess`). Check what `relax.py` already does before adding anything.
- **category_l1** (only asked when the parser found no category): above its cut-off, add it the way `understand.category` says (boost by default); "unclear" adds nothing.
- **specificity**: 0 adds clarifying chips (see routing). It does not change the plan.
- **needs_explanation**: no plan change; carry it on the Decision so Phase 6 knows to write reasons.
- **reference** (see resolve_reference below).

Keep every change small, explicit and switchable in config (`config/retrieval.yaml` → a new `laya_plan` block), so ablation can turn each one on and off.

### resolve_reference

- `last_results`: the plan's scope is the shown set (for refine and questions) or the anchor is the centroid of the top 3 shown (for "more like these").
- `one_shown_product`: an ordinal in the message ("second", "doosre", "last", "2nd": the parser and `build_laya_data.py` have the ordinal word lists) picks `shown[i]`; otherwise `focus_asin`; otherwise ask which.
- `uploaded_image`: anchor is the uploaded image vector (`use="image"`); if no image in the session, ask for one.
- `named_product`: keyword search on `p.named_product` (the parser fills it), take the top hit as the anchor if its title matches well; otherwise treat as new_search with the name as search text.
- `none`: no anchor.

### Merge for refine

New constraints replace old ones of the same kind (a new colour replaces the old colour; a new budget replaces the old budget); constraints of other kinds are kept; an exclusion ("not nike") is added; a "cheaper" word with no number sets `max_inr` to about 80% of the median price of the shown set. Write the rules as a table in the module docstring and test each one.

### Degradation (docs/12)

- Laya missing, slow or failing: rules-only route (planner plan, intent `new_search` unless `command_only`, the off-topic blocklist still works). Log it. Tests must cover this.
- Encoder missing: the engine already falls back; do not duplicate.

Record as "Step 5.7 results" with: files, the routing table as built, the plan rules, timings per stage for 50 G1 turns, tests added.

---

## 8. Step 5.8: Laya targets on G1, ablation rows 6–7

### Laya on G1

Run `eval/laya_g1.py` with the shipped model, calibrated, at the shipped precision. Fill the targets table of section 3. Per language. Per class with counts. Reliability table and the 0.8 bin.

### Retrieval on G1

Write `eval/ablation_g1.py` (reuse what you can from `eval/ablation.py`: row definitions, query vector caching, latency aggregation). For each G1 row with `rel`:

- **Turns with context** (`context.has_results` with `last_query`, or `focus_product`, or `has_image`): build a session first. Run `last_query` through the same configuration to get `shown`; for `focus_product`, find the product by keyword search on the title and set `focus_asin`; for `has_image`, find a product matching the turn's `rel` and use its stored image vector as the "uploaded" vector, and say in the report this is a stand-in. Then run the turn.
- **Scoring** with `eval/g1.py`'s `grade` and `hard_ok`:
  - nDCG@10 with gains 0/1/2 (grade). Ideal DCG from `catalog_matches`: fill the ideal top 10 with grade 2 up to `full`, then grade 1 up to `hard`.
  - Constraints@10: share of the top 10 that `hard_ok`.
  - Zero-result rate: share of searches returning nothing.
  - Per group nDCG@10 (use `rel.g[0]` or the expected `category_l1`), weakest group.
  - Recall@50 on G1: hard-relevant found in the top 50 divided by `min(50, catalog_matches.hard)`. Report it, but say it is not the G2 Recall@50.
  - Rows with `absent: 1`: score them, but report them separately as well; the user will want to see how "not in catalog" behaves.
- **Latency**: `search_total` median and p95 like G2, plus Laya ms per turn as its own column.

### The ablation rows (docs/09 table)

Fill on **both G1 and G2**:

| # | Configuration | How |
|---|---|---|
| 5 | Text + image + keyword, equal weights | Same as G2 row 5 (re-run on G1 for the baseline) |
| 6 | + filters from the rule parser | Row 5 + `planner.to_plan` from the rule parser, **ranker off**, `understand` modes as in `config/retrieval.yaml` |
| 7 | + Laya plan (dynamic weights, brand role) | Row 6 + `apply_laya` with the shipped model, ranker off |
| 8 | + feature ranker and variety | Row 7 + ranker and variety (the full system) |

On G2, row 6 needs no Laya; row 7 runs Laya on G2's 2,000 queries (they have no context, so it is quick). Add rows 6–7 (and the new row 8) to `eval/ablation_g2.md` and a new `eval/ablation_g1.md`, keeping the old G2 row 8 visible and labelled as "row 8 before Phase 5".

### Re-check the filter or boost choice on G1

5.1 chose boosts for category, colour, pattern and gender based on G2, which has one right answer per query and favours recall. On G1, run the full system (row 8) with each switch in `config/retrieval.yaml` → `understand` flipped to `filter`, one at a time, and with all three flipped. Keep the setting that gives the best G1 nDCG@10 **unless** it drops G2 Recall@50 under 0.85 or the G1 zero-result rate above 0%. Say what changed and why.

### Book budgets (needs the user's decision)

Only one book in the catalog has a ₹ price. docs/11 says books with no ₹ price are hidden and the result says how many, which would hide every book for "novels under 300". **Ask the user before 5.8** which of these to build:

- (a) Ignore budgets on books: search books as if no budget, and add a note on the Decision ("most books here have no listed price"). Recommended: it is the only option that returns books.
- (b) Keep the rule: hide unpriced books and say so plainly. The two G1 book-budget turns then return nothing and fail the zero-result target.

Whichever they choose, update docs/11 and progress.md "Decisions log", and make G1's two book-budget turns score the chosen behaviour.

### The 50 by-eye checks

G1 marks 50 searches with `eye: 1`. Write their top 10 (title, price, brand, colour, group, grade) to `data/eval/g1/eye_top10.md` for the user to read. Do not judge them yourself as if you were the user; you may add your own notes in a separate column marked as yours.

### What to do with the results

| Result | Action |
|---|---|
| All Laya targets met | Phase 5 exit condition holds for Laya. Go on |
| A Laya target missed by ≤ 3 points | Tell the user; propose either one G1-informed round (if any are left) or revising the target with a reason (docs/09: "targets are first guesses. Revise them after the first full measurement, and write down why") |
| A Laya target missed by more | Back to 5.4's decision table. Do not mark Phase 5 done |
| Row 7 does not beat row 6 on G1 nDCG@10 or Constraints@10 | docs/09: "If a row does not improve on the one above it, that component is cut or reworked." Check each part of `apply_laya` on its own (config switches) and keep only the parts that help. Report the ones that did not help: "reporting a component that did not help is as credible as reporting one that did" |
| Row 8 below row 7 on G1 | Expected risk from Phase 4; tuning the ranker is Phase 8. Report it, do not tune the ranker now |
| G1 ranking targets missed (nDCG@10 < 0.70, Constraints@10 < 95%, weakest group < 0.60, zero results > 0%) | Report them. They are Phase 8's to meet; note the weakest groups and the likely causes |

Record as "Step 5.8 results".

---

## 9. How to update progress.md

progress.md is the project's memory. Every step you finish updates it, in the existing style: plain sentences, tables for numbers, dates written as 2026-MM-DD, no calendar plans.

For each step:

1. **"Phase 5 steps" table**: set the status cell, for example `done 2026-10-20; see "Step 5.4 results"`.
2. **A new section "Step 5.N results"**, placed after "Step 5.3 results" and before "Phase 6 steps", with the same shape as 5.1–5.3: one line saying when it was done and what it is; "What was built" (table of part and where); the numbers (tables); "Choices and open points".
3. **"Now" section** at the top: rewrite the Phase 5 bullet list so it says what is done and what is next. Keep it short.
4. **"Phases" table**: Phase 5 row status, for example `doing (5.1–5.5 done)`, and `done` when the exit condition holds.
5. **"Decisions log"**: every decision with its reason (shipped checkpoint, precision, thresholds, bilingual result, book budgets, filter or boost choice).
6. **"Measured numbers"**: Laya speed and memory on the laptop.
7. **"Environment notes"**: anything a later session needs (the venv, the Kaggle dataset and kernel slugs, the Hub repo, how to rebuild ONNX Laya).
8. **"Open from 5.x"**: keep the list of things waiting on the user.

When Phase 5 is done, add a "Phase 5 summary" section like "Phase 3 summary" and "Phase 4 summary" (what came out, how each step went, decisions, cost in GPU hours, lessons, open points), and update `phase4/use.md` or write `phase5/use.md` with how to run the router, the evals and the training builds.

Commit after each step with progress.md in the same commit.

---

## 10. Things waiting on the user (do not do these for them)

- Hand check of `data/laya/check_sample.jsonl` (300 rows). Not blocking.
- Reading `eval/g1/*.yaml`. Changes are free until 5.4 reports a G1 number; any change after that must be logged with the reason, and every G1 number after it re-run.
- The book budget decision (section 8). Blocks 5.8.
- Which Hub repo holds the Laya weights (section 4). Blocks the upload, not the training.
- Kaggle quota checks, if you cannot see them.
- Any change to the `laya` pin or to a target in docs/09.

## 11. Open points from 5.1 that touch 5.7–5.8

Handle them where cheap; otherwise carry them as open points, do not let them block the exit:

- `plan.slots` (RAM, size, pack weight, fits model, age, excluded materials) is not read by anything. docs says the ranker uses them "from step 5.8": a small slot-match boost in `rank.py` for the slots that have catalog keys (`ram_gb`, `size_uk`, `pack_weight_g`, `capacity_litres`, `volume_ml` and others named in `config/category_profiles.yaml`). Measure it on G1 like any other ablation change.
- "Like nike but cheaper": the below-that-brand's-median-price rule (see `compared_against` above).
- "Shirt and matching trousers" (two products in one message) is not split. Leave it.
- Romanised Hindi beyond the lexicon is left to the multilingual model, if it ships.

## 12. Order of work, compressed

1. Read the docs listed at the top. Set up `.venv-laya`. Read the `laya` wheel and write down the real API.
2. 5.4: CPU smoke test, Kaggle dataset, kernel template and builder, pilot, `en-base`, `ml-base`, maybe `en-typed`. `eval/laya_g1.py`. Decide by the table. progress.md. Commit.
3. 5.5: temperatures on calib, thresholds on calib + dev, ONNX export, 8-bit check, laptop speed. progress.md. Commit.
4. 5.6: gate on G1 English rows; decide; Hinglish separately. progress.md. Commit. (End-to-end nDCG check after 5.7.)
5. Ask the user the book budget question now, so the answer is ready for 5.8.
6. 5.7: session store, Laya agent, router, `apply_laya`, references, merge, degradation, tests, CLI. progress.md. Commit.
7. 5.6 end-to-end check.
8. 5.8: Laya on G1, `eval/ablation_g1.py`, rows 6–7 (and new row 8) on G1 and G2, filter or boost re-check, eye file, targets table. progress.md, Phase 5 summary, usage guide. Commit.
9. Report to the user: which targets are met, which are not and why, what is waiting on them.
