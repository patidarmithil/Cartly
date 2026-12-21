# 05 — Laya Decision Layer

## What Laya is

Facts from the [model card](https://huggingface.co/Infin8-AI/laya) and the [`laya` package page](https://pypi.org/project/laya/):

| Property | Value |
|----------|-------|
| Kind | A non-autoregressive decision model. It reads a state plus typed questions and returns typed answers with probabilities. It never generates text |
| Architecture | An encoder with a small decision head. Each answer option is scored at its own mask token in one forward pass |
| Checkpoints | `laya`: ModernBERT-large, ~421M parameters, English, 512-token context. `laya-multilingual`: mmBERT-base, ~322M parameters, 100+ languages |
| Question types | `choice` (pick one label), `score` (an ordinal level), `noul` (probability a statement is true) |
| Licence | Apache 2.0 |
| Runtimes | PyTorch, ONNX Runtime, an HTTP server (`laya-serve`) |
| Reported CPU speed | On a 28-thread CPU: about 113 ms per question for English, 48 ms for multilingual |
| Stated limits | Base checkpoints score near chance without fine-tuning. Accuracy falls past ~20 options per choice. Shipped probabilities are over-confident and need recalibration |

The repository in `read.md` is `Infin8-AI/laya`. The package documentation loads from `convaiinnovations/laya`. They carry the same card. **Pinned on 2026-10-17** (Phase 0, step 0.5): `convaiinnovations/laya` and `convaiinnovations/laya-multilingual` at the package's own reviewed revisions, with `laya==0.4.10`; see `laya` in `config/settings.yaml`. `Infin8-AI/laya` is a stale mirror (last changed 2026-09-23, no downloads), and the package never loads it.

## Why it fits, and where it does not

A shopping turn needs several small judgements before any search runs. Asking a generative model for them costs seconds on two cores. Laya answers all of them in one encoder pass.

But Laya **classifies**. It cannot pull "₹3,000" or "Nike" out of a sentence. So understanding is split three ways:

| Layer | Good at | Cost *(estimate)* | Share of turns |
|-------|---------|-------------------|----------------|
| **Rule parser** | Exact extraction: prices, colors, known brands, sizes, numbers, sort and paging words | 2–5 ms | Runs on every turn |
| **Laya** | Judgement with fixed answers: intent, reference, role, tone | 150–600 ms | Most turns |
| **Qwen rewrite** | Untangling a confusing sentence into a clean query | 2–4 s | Rare. Only when Laya is unsure |

### What the rule parser extracts

| Slot | Method | Examples handled |
|------|--------|------------------|
| Price | Regex with unit words | "under ₹3,000", "below 3k", "between 2000 and 5000", "3000 ke andar", "5000 se kam" |
| Brand | Dictionary of every catalog brand, matched with a fast multi-pattern search | "nike", "boat", "samsung" |
| Color | Lexicon mapped to the ~25 catalog colors, including Hindi words | "navy", "maroon", "kala", "neela" |
| Category | Synonym table to our categories | "sneakers" → sports shoes, "kurti" → kurtas |
| Size and specs | Regex | "size 9", "XL", "16GB RAM", "55 inch" |
| Commands | Small exact phrase list | "sort by price", "show more", "cheapest first", "sasta dikhao" |
| Pack and quantity | Regex with unit words | "5kg", "500 g", "pack of 10", "1 litre" |
| Book slots | Author dictionary from the catalog, plus small lists | "by Morgan Housel", "paperback", "Hindi", "under 200 pages", "class 10", "UPSC" |
| Digital slots | Small lists and regex | "for Mac", "1 year", "3 devices", "gift card 500" |
| Fits | Model and vehicle dictionaries | "for iPhone 15", "for Swift" |
| Age | Regex and a band lookup | "for 3 year old", "toddler" |
| Negation | A cue word in front of a known value | "not leather", "without sugar", "no polyester" → `exclude` |

A message that is *only* a command ("sort by rating") is handled from the phrase list and skips Laya entirely.

The parser also keeps a short blocklist of obvious off-topic openers ("write", "essay", "poem", "code for"). A match returns the fixed redirect without Laya, so off-topic detection still works when Laya is switched off at degradation level 2 ([12](12-guardrails.md)).

**The category is resolved first, because it decides what other words mean.** Once the group is known, its category profile ([11](11-query-cases-by-category.md)) is loaded and the remaining slots are read through it. "500" is a budget for shoes, a face value for a gift card and a page count after the word "pages". "kg" is a pack weight for rice and an equipment weight for dumbbells.

**Two category words: the later one is the product.** In "iPhone 15 cover" and "laptop bag" the last category word is what the user is buying; the earlier one becomes a `fits_model` filter or a keyword. This head-noun rule is cheap and usually right. Where Laya's `category_l1` disagrees above the confidence cut-off, Laya wins.

## The question pack

One Laya call, one state, these questions. Every `choice` but one stays under ten options. `category_l1` has 19 (18 groups plus "unclear"), which is right at the edge of the roughly 20 the card recommends, so its accuracy is checked on its own. If it is weak, split it into two questions: a super-group of five, then the group inside it.

| Key | Type | Question | Options or levels |
|-----|------|----------|-------------------|
| `intent` | choice | What is the user trying to do? | new_search, refine, sort_or_page, similar_to, product_question, compare, chitchat, out_of_scope |
| `reference` | choice | What do "it", "this", "these" point to? | none, last_results, one_shown_product, uploaded_image, named_product |
| `brand_role` | choice | How is the mentioned brand meant? | no_brand, made_by_brand, logo_or_print_on_item, compared_against |
| `visual_intent` | noul | The user is describing how the product should look | probability |
| `needs_explanation` | noul | The user wants advice or reasoning, not just a list | probability |
| `budget_strictness` | score | How firm is the budget? | 0 none, 1 loose, 2 stated, 3 strict |
| `specificity` | score | How well specified is the request? | 0 vague, 1 partial, 2 clear, 3 exact |
| `category_l1` | choice | Which product group? Asked only when the rule parser found no category | The 18 groups plus "unclear" |

`named_product` covers "books like Atomic Habits" and "phones like the OnePlus Nord": the user points at a product by name that is not on screen. The retrieval layer then finds that product by keyword and uses its stored vectors as the anchor.

`visual_intent` is still asked for `minimal` groups, but the profile ignores it there, since those groups have no image vectors.

`brand_role` is the question that solves "blue jeans having nike design". Rules can see the word *nike*. Only a judgement can tell whether the user wants jeans made by Nike or jeans with a Nike-style print.

### The state Laya reads

Kept short, because encoder time grows with length. Target under 120 tokens.

```json
{
  "message": "similar blue jeans having nike design",
  "found": {"color": "blue", "category": "jeans", "brand": "nike"},
  "context": {"has_results": true, "focus_product": "Levi's 511 slim jeans", "last_intent": "new_search"}
}
```

Passing what the rules already found lets Laya judge the *role* of each item instead of rediscovering it.

### A call

Shape taken from the package documentation. Not run against our data yet.

```python
res = agent.predict(state, questions)
res["answers"]["intent"]["choice"]        # "similar_to"
res["answers"]["brand_role"]["choice"]    # "logo_or_print_on_item"
res["answers"]["visual_intent"]["probability"]
```

## From answers to action

| Condition | Action |
|-----------|--------|
| `intent` confidence ≥ 0.75 | Follow the routing table in [01](01-architecture.md) |
| `intent` confidence 0.45–0.75 | Follow the top intent but prefer the safe variant: treat as a new search and keep prior filters as soft |
| `intent` confidence < 0.45 | Slow path: Qwen rewrites the message into a clear query, then rules and Laya run again once. The rewrite is schema-constrained: it can return a search string and nothing else. An empty or off-schema result falls through to clarifying chips |
| `specificity` = 0 | Do not search blindly. Show three or four clarifying chips ("For men or women?", "Any budget?") next to a broad result |
| `reference` is a shown product but none is in focus | Ask which one, with the cards highlighted |
| `out_of_scope` | Fixed polite redirect. No model call |

The thresholds are placeholders. They are set from the calibration data in Phase 5, by choosing the point where routing errors stop falling.

## Fine-tuning plan

The base checkpoints are not usable as they are, so this is required work, not an optional improvement.

| Step | Detail |
|------|--------|
| 1. Label spec | Write one paragraph per option with three positive and three near-miss examples. Ambiguity here becomes label noise later |
| 2. Data | ~20–30k decisions from the synthetic set in [03](03-offline-feature-pipeline.md): template queries, model-written queries, follow-up turns, Hinglish variants. Plus ~1,500 hand-checked |
| 3. Balance | No intent below 5% of examples. Over-sample the rare ones: `compare`, `similar_to`, `logo_or_print_on_item` |
| 4. Train | The package's Kaggle notebook on two T4s. The card reports about 4–5 hours for four epochs over ~30k questions |
| 5. Calibrate | Fit one temperature per question type on a held-out split that was **not** used in training |
| 6. Thresholds | Choose confidence cut-offs from the calibrated probabilities |
| 7. Export | ONNX. Test an 8-bit quantized copy and keep it only if accuracy drops under one point |
| 8. Test | Score on the 300 hand-written queries. Record accuracy per question |

Targets on the hand-written set:

| Question | Target |
|----------|--------|
| `intent` | ≥ 90% accuracy |
| `reference` | ≥ 88% |
| `brand_role` | ≥ 85% |
| `visual_intent`, `needs_explanation` | ≥ 0.90 AUC |
| Calibration | When the model says 80%, it is right 75–85% of the time |

## English or bilingual: the gate

Two candidates are trained on the same data.

| | English checkpoint | Multilingual checkpoint |
|---|--------------------|-------------------------|
| Base | ModernBERT-large | mmBERT-base |
| English strength | Higher. The card reports 0.783 vs 0.657 on an English intent benchmark before tuning | Lower before tuning |
| Hinglish | Not supported | Supported |
| Speed | Slower. About 2.4× the per-question time in the card's CPU numbers | Faster |

So the trade is unusual: the bilingual model is the *faster* one and possibly the less accurate one. The rule you set decides it:

1. Train both. Score both on the **English** hand-written set.
2. If the multilingual model is within **5 points** of the English one, ship bilingual. It is also quicker.
3. If the gap is **5–10 points**, try one round of fixes (more data for weak intents, longer training). Re-test.
4. If the gap stays **above 10 points**, ship English only. Hinglish becomes a future item.
5. Either way, also check that search quality (nDCG@10) on English queries does not fall by more than 5% end to end.

Hinglish queries are scored separately. They decide whether Hinglish is worth advertising, not whether English users are harmed.

## Serving on the user's machine

| Setting | Choice | Reason |
|---------|--------|--------|
| Backend | ONNX Runtime, loaded inside the API process | No HTTP hop, no second server |
| Precision | Full precision first; 8-bit if it passes the accuracy check | 8-bit gave nothing on the laptop in step 5.5 |
| Threads | 4 by default, from config; 2 measured as the low-end figure | The user's browser shares the CPU |
| Input length | State under 120 tokens, hard cap at 256 | Time scales with length |
| Warm-up | One dummy call at start-up | The first call is slow |
| Decision cache | Keyed by normalised message plus a hash of the state | Repeated and common queries cost nothing |

**Speed was the open risk, and it decided the runtime form (2026-10-18, step 5.5).** Laya proper encodes `[question and option texts] + state` once per question, because its encoder is bidirectional and the state cannot be shared between questions. Our pack is about 880 tokens a turn, and the fine-tuned multilingual model took 2.0 s on two laptop cores with ONNX (the English one 4.6 s). None of the fallbacks above came close: 8-bit gave nothing on the laptop, the state is already about 45 tokens, four questions still took 1.0 s, and a speculative search only hides the wait on new searches.

So the shipped decision model is **one-pass Laya heads** (`backend/app/understand/laya_heads.py`): the encoder fine-tuned as Laya in step 5.4 reads the state once (`[CLS] state [SEP]`, the same JSON state), and each question of the pack has its own attention pooling and linear layer over the shared hidden states. The option texts are no longer read at run time; the heads learn the fixed options of `questions.py`, so changing an option still means retraining, as before. The question types, labels, temperatures per type and routing cut-offs are unchanged. The trade: a new question cannot be asked without training a head for it, and the package's runtime (`laya.load`, `ONNXAgent`) is not used at run time; `laya` is still used to train the encoder and to read its checkpoint. One pass on the multilingual encoder takes about 87 ms (dev) and 56 ms (G1) on two laptop cores with ONNX, and scores at least as well as the full Laya models on G1 (see progress.md, "Step 5.5 results"). Phase 1 still measures it at 4 threads.

## Optional experiment: Laya as a judge

`read.md` suggests testing Laya for product suitability. With a `score` question such as "How well does this product fit the user's need?" applied to the top eight candidates in one batch, Laya could act as a cheap reranker. It costs one more encoder pass per candidate, so it is off by default and gets tested in Phase 8 for whether the nDCG gain is worth the added time.

## Risks

| Risk | Response |
|------|----------|
| Too slow on a laptop CPU | Met by the one-pass heads (above); Phase 1 confirms at the default thread count |
| Synthetic training data does not look like real queries | Hand-written test set is the judge. Add real queries from your own usage as they accumulate |
| Over-confident probabilities | Calibration is a required step, with thresholds chosen after it |
| Label ambiguity between `refine` and `new_search` | Written label spec with near-miss examples. When unsure, the safe route is a new search with soft prior filters |
| Package or checkpoint changes | Pin exact versions and keep a copy of the weights on the Hub |
