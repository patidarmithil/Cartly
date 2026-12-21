# 06 — Qwen Language Layer

## Role

Qwen is the only part of Cartly that writes sentences. It has three jobs online and three offline.

| Online (small Qwen, on the user's machine) | Offline (larger Qwen, on Kaggle GPUs) |
|--------------------------------|---------------------------------------|
| **Note:** one or two sentences on why the top results fit | **Vision tagging:** read each product image, write attributes and a caption |
| **Answer and compare:** questions about products already on screen | **Teacher:** write descriptions, review summaries, synthetic queries |
| **Rewrite:** turn a confusing message into a clear query (slow path only) | **Distillation data:** write ideal short answers for LoRA training |

What Qwen never does online: search, filter, sort, rank, or supply a fact. Every price, rating and feature in its output must come from the fields it was handed.

## Which Qwen

`read.md` names Qwen3-1.7B. The decision since then is "Qwen family, size chosen by benchmark". These are the candidates.

| Model | Size on disk at 4-bit *(estimate)* | Why it is on the list |
|-------|-------------------------------------|-----------------------|
| Qwen3-0.6B | ~0.4–0.5 GB | Fastest. Enough for a two-sentence note if prompts are tight |
| Qwen3.5-0.8B | ~0.6 GB | Newer generation, similar speed class |
| Qwen3-1.7B | ~1.1–1.3 GB | The original plan. Quality baseline |
| Qwen3.5-2B | ~1.4 GB | Newer, slightly larger quality option |
| Qwen3-4B or Qwen3.5-4B | ~2.5 GB | Reference for "how good could it be". Expected too slow on a laptop CPU |

### Why size matters so much here

On CPU, time has two parts: reading the prompt and writing the answer.

```
time to first token ≈ new prompt tokens ÷ prompt speed
total time          ≈ time to first token + output tokens ÷ generation speed
```

With about 170 new prompt tokens and a 60-token answer, and **assumed** speeds on two CPU cores (written when an ARM VM was planned; not measured, shown only to explain the shape of the problem):

| | Assumed prompt speed | Assumed generation speed | First token | Total |
|---|---------------------|--------------------------|-------------|-------|
| A ~1.7B model | 20 tokens/s | 9 tokens/s | ~8.5 s | ~15 s |
| A ~0.6B model | 60 tokens/s | 25 tokens/s | ~2.8 s | ~5.2 s |

If real speeds are anywhere near these, the 1.7B model misses the 3–5 s target by a wide margin and a 0.6–0.8B model just meets it. Phase 1 replaces the assumed speeds with measured ones.

### Selection rule

Run every candidate on the reference laptop with the real prompt, at the default thread count. Choose the **largest** model that meets all three:

1. First token within 2.5 s at the median.
2. A 60-token note finished within 6 s at the median.
3. Faithfulness of at least 97% on the test set (below).

If none meets them, the smallest model ships and the note becomes optional, shown after the code-built summary.

## Runtime

llama.cpp's server, one model, one slot, behind the API.

| Setting | Value | Reason |
|---------|-------|--------|
| Format | GGUF, Q4_K_M | The usual balance of size and quality. Also test Q5 and Q8 on the smallest model, where there is RAM to spare |
| Context | 2,048 tokens | Prompts are under 500 tokens. A small context saves memory and time |
| Threads | 2 | Both cores |
| Parallel slots | 1 | Two generations at once on two cores would make both slow |
| Thinking mode | Off | Reasoning tokens are pure latency for a two-sentence note. Qwen3 needs it switched off in the chat template; the small Qwen3.5 models have it off by default |
| Sampling | Temperature 0.7, top-p 0.8, top-k 20 | Qwen's published non-thinking settings. Lower the temperature to ~0.3 for factual answers |
| Output cap | 60 tokens (note), 110 (compare), 80 (answer) | Hard limit on worst-case time |
| Prompt cache | On | The fixed opening is processed once and reused by every request |
| Memory lock | On | Stops the model being swapped out |
| Warm-up | One request at start-up | Loads weights and fills the prefix cache |

A starting command, to be checked against the installed llama.cpp version:

```bash
llama-server -m qwen.gguf -c 2048 -t 2 -np 1 --mlock --jinja --chat-template-kwargs '{"enable_thinking":false}'
```

## Prompt design: a strict token diet

Prompt length is the main cost, so the prompt is built to be short and to share a long fixed start.

```
[FIXED OPENING, ~150 tokens, identical for every request, cached]
You are Cartly's shopping guide. Use only the FACTS below.
Never state a price, rating or feature that is not in FACTS.
Write plain sentences. No lists unless TASK is compare. Prices in ₹.

[PER REQUEST, ~170 tokens]
TASK: note
NEED: blue jeans with a nike print, similar to the Levi's 511 they liked
FACTS:
1 | Nike Sportswear denim, slim | ₹3,299 | 4.3★ 2.1k | blue, swoosh on pocket | comfy, runs small
2 | HRX graphic jeans | ₹1,499 | 4.0★ 8k | blue, sporty logo print | good value
3 | ...
```

| Rule | Why |
|------|-----|
| One fixed opening for all three tasks | A single cached prefix serves every request. The task is a one-word switch after it |
| Four products at most, one line each | Each line is ~30–35 tokens. A fifth product costs more time than it adds value |
| Facts are pre-trimmed by code | Short title, price, rating, three attributes, one pro and one con from the review summary |
| The user's need is restated by code | Built from the query plan, so Qwen sees a clean need instead of raw chat history |
| No conversation history in the prompt | Memory lives in the session state, not in Qwen's context. This is what keeps prompts short on turn ten |

## Keeping it truthful

Small models invent details. Three defences, cheapest first:

1. **Narrow input.** Qwen sees only compact facts for products that are on screen.
2. **Checked output.** After generation, code extracts every number and product name from the text. Any price or rating not present in the facts fails the check. A failed sentence is dropped. If nothing survives, the code-built summary is shown alone.
3. **Never the only source.** Cards with code-built match reasons are already on screen. A weak note costs little.

The faithfulness test set is 100 prepared (facts, need) pairs. An answer passes if it contains no unsupported number or feature. Target: at least 97% pass before the output check, 100% after it.

## What the user sees, in order

1. Cards with match reasons, written by code. Instant and always true.
2. A one-line headline, also from code: "Top pick: Nike Sportswear denim — ₹3,299, 4.3★, has the swoosh print."
3. Qwen's note streams in beneath it and adds judgement the code cannot: trade-offs, who each option suits.

If Qwen is slow, queued or switched off, steps 1 and 2 still make a complete answer.

The note streams one checked sentence at a time (decided 2026-10-22, Phase 6). Tokens are held until a sentence is complete, the output check runs on it, and only a passing sentence is sent, so nothing the check drops is ever on screen. The first words therefore arrive with the first full sentence, not the first token.

## Note style per group

Each category profile ([11](11-query-cases-by-category.md)) carries one line that is added to the task part of the prompt. It tells Qwen what a useful note looks like for that group.

| Group type | A useful note says | It must not say |
|------------|--------------------|-----------------|
| Fashion | How the picks differ in look, fabric and price | Anything about fit on the user's body |
| Electronics | The spec trade-off between the top picks | A spec that is not in FACTS |
| Books | Who each book is for and at what level | Plot details or claims about the content beyond the description |
| Grocery | Pack size and price per unit | That a food is healthy, safe or suitable for a condition |
| Beauty | What the product says it is for | That it will work, or anything medical |
| Digital goods | Platform, licence length, what is delivered | That a code will work in the user's region |

Questions about health, safety or medical suitability ("is this safe in pregnancy?", "good for diabetics?") never reach Qwen. They get a fixed reply that Cartly cannot advise on this, followed by the facts printed on the listing.

## When Qwen is skipped

| Situation | Why no call |
|-----------|-------------|
| Chitchat and out of scope | Fixed replies chosen by code. A free-writing call here is how off-topic conversation would start ([12](12-guardrails.md)) |
| Sort, page, add or remove a filter | Nothing to explain. The result is the answer |
| "More like this" | The cards are self-explanatory |
| `needs_explanation` is low and the query is specific | The user wants products, not prose |
| The same question about the same products was answered recently | Served from the response cache |
| Another generation is running and two are already queued | Load shedding. Show the code-built headline only |

## Larger Qwen, offline

| Job | Candidate models | Notes |
|-----|------------------|-------|
| Vision tagging | Qwen3-VL 4B or 8B; Qwen3.5 4B or 9B | 4-bit on a T4. Chosen by the 500-product pilot in [03](03-offline-feature-pipeline.md) |
| Teacher | The largest Qwen that fits a T4 at 4-bit | Batch generation with schema-constrained JSON |
| Text embedding | Qwen3-Embedding-0.6B | Also runs online for queries, so the family story holds end to end |

Using Qwen models offline as well means the project can say honestly: Laya decides, Qwen sees, Qwen embeds, Qwen explains.

## LoRA: last, and only if needed

`read.md` already says this and it stays. Order of attempts when quality is short:

1. Fix the prompt and the facts format.
2. Try the next model size up, if latency allows.
3. Only then fine-tune.

| Item | Plan |
|------|------|
| Data | 2–5k examples: compact facts plus need, and the ideal short answer written by the teacher model, then filtered by the same faithfulness check and spot-read by hand |
| Method | QLoRA on a free Kaggle T4, small rank, a few epochs |
| Output | Adapter merged into the base model, converted to GGUF, quantized to Q4_K_M |
| Gate | Must beat prompt-only Qwen on faithfulness and format, and not be slower |

The likely benefit is not smarter answers. It is that a tuned model follows the format with a much shorter fixed opening, which saves prompt tokens.

## Hinglish

If the bilingual gate in [05](05-laya-decision-layer.md) passes, Hinglish queries are understood by the rules, Laya and the multilingual encoders. Whether a sub-1B Qwen *writes* good Hinglish is a separate question and gets its own small test. The safe default is to understand Hinglish and reply in simple English.

## Risks

| Risk | Response |
|------|----------|
| Every candidate is too slow | Code-built headline is the answer; the note becomes an optional extra |
| The smallest model writes poorly | Tighter format, then LoRA |
| Invented facts | Output check with a code-built fallback |
| Thinking mode does not switch off in some builds | Reports conflict across llama.cpp versions. Verify on the pinned build in Phase 1 |
| Product text contains instructions ("ignore previous...") | Facts are delimited and treated as data. Qwen has no tools, so the worst case is a bad sentence that the check removes |
| User message tries to override instructions or pull Qwen off topic | On the note path Qwen never receives the raw message, only the need rebuilt by code from the query plan. On the rewrite path the output is schema-constrained. See [12](12-guardrails.md) |
