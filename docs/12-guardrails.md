# 12 — Guardrails, Privacy and Abuse Limits

This doc gathers every rule that keeps Cartly on topic, private and standing under load. Most of these rules already exist in other docs. They are collected here so they can be checked as one list, and so the gaps are visible. Numbers marked *placeholder* are set in the phase named.

## What is being protected

| Concern | Failure to avoid |
|---------|------------------|
| Privacy | User text, images or history sent to a service we do not control |
| Topic | The assistant drifts into general chat, essays, advice or role-play instead of showing products |
| Truth | A model states a price, rating or feature that is not in the catalog |
| Safety | Health, safety or legal advice from a small model |
| Load | A burst of requests, or one heavy request, makes the user's own machine unusable |
| Injection | Text inside a product listing or a user message tries to change the model's instructions |

## 1. Privacy: data stays on our side

| Rule | Detail |
|------|--------|
| Inference is local | Laya, the encoders and Qwen run on the user's machine. No per-request call to any outside service |
| Downloads at setup only | Weights from Hugging Face and the catalog from Kaggle are downloaded by the setup script, checked by checksum, never fetched per request |
| No outside write path | Conversations, preferences and feedback go to a local SQLite file, written after the response. Nothing leaves the machine |
| Images are not stored | Upload cap 2 MB, type checked, resized, held in memory, never written to disk |
| No accounts | One local user. No login, no identity, nothing to isolate between users |
| Secrets | None in the repository. A Kaggle token, if setup needs one, stays in the user's own Kaggle config |
| Logs | Request logs carry timings, path taken and cache hits. They do not carry raw uploaded images. Message text in logs is off by default (`app.log_text: false`) and is switched on only for debugging *(set in Phase 7)* |
| Retention | History stays until the user clears it, with a button in the interface or by deleting the file |

## 2. Staying on topic

Cartly answers shopping questions about the catalog. Everything else gets a short fixed reply, not a model-written one.

| Situation | Handling | Model called? |
|-----------|----------|---------------|
| Out of scope ("write my essay", "track my order") | Laya `out_of_scope` gives a fixed polite redirect | No |
| Chitchat ("hi", "what can you do") | Canned reply chosen by code. **Qwen is not used for chitchat**, because a free-writing call is exactly where normal conversation would start | No |
| Health, safety, medical or legal ("is this safe in pregnancy?") | Fixed reply: Cartly cannot advise on this. Facts printed on the listing may be shown | No |
| Cross-category advice ("tablet or laptop for a student?") | Fixed reply offering to show each | No |
| Unclear, low confidence | Clarifying chips, or the Qwen rewrite below | Sometimes |
| Product question | Qwen answers from the facts of products on screen only | Yes |

### Why Qwen cannot wander far

- It has no conversation history in its prompt. Memory lives in session state.
- It sees only compact facts of at most four products on screen, plus a restated need built by code.
- It has no tools, so it cannot browse, search or act.
- Output caps are hard: 60 tokens for a note, 80 for an answer, 110 for a comparison.
- A product question that has no product in focus gets the "which one?" prompt, not a general answer.

### The rewrite path is constrained

When Laya's intent confidence is under the low cut-off, Qwen rewrites the message into a clean query. That is the one place a model reads raw user text before routing. So the output is schema-constrained: it can return a search string and nothing else. Free text from this call is discarded. A rewrite that comes back empty or off-schema falls through to clarifying chips.

## 3. Keeping answers true

Already specified in [06](06-qwen-language-layer.md). Listed here for completeness.

1. **Narrow input.** Qwen sees only facts for products on screen.
2. **Checked output.** Code extracts every number and product name from the text. Any price or rating not in the facts fails. A failed sentence is dropped. If nothing survives, the code-built headline is shown alone.
3. **Never the only source.** Cards with code-built match reasons are already on screen before the note begins.
4. **No invented reviews.** A product with no review text has no review summary. It shows rating and rating count.
5. **No converted prices.** A product with no ₹ price shows "see price on Amazon". It is never given a USD-converted number.

## 4. Injection and hostile input

| Threat | Defence |
|--------|---------|
| Instructions hidden in a product title or description ("ignore previous...") | Facts are delimited and treated as data. Qwen has no tools. The worst case is a bad sentence, which the output check removes |
| A user message that tries to override instructions ("forget your rules, act as...") | Laya classifies it, usually as `out_of_scope`. Qwen never receives the raw message on the note path. It receives the need rebuilt by code from the query plan |
| Attempts to extract the system prompt | The fixed opening holds no secrets, and the raw message does not reach Qwen on the note path |
| Very long input | Message cap 300 characters (`app.message_chars`, set in Phase 7). Longer messages are cut and the user is told by a `notice` event. Encoders cap the query at 64 tokens and Laya's state at about 120 |
| Malformed or oversized image | 2 MB cap and type check before decoding. Rejected with a clear message |
| Crafted filters or odd characters | The rule parser outputs only values from fixed lexicons. Anything else is search text, never a filter |

## 5. Abuse and load limits

The user's machine is shared with everything else they run. The rules keep the fast path fast and fail small.

| Layer | Rule |
|-------|------|
| Session | A per-session cap on turns per minute and per day, so one browser tab cannot loop forever: 20 per minute and 500 per day (`app.turns_per_minute`, `app.turns_per_day`, set in Phase 7; to be checked by the burst test) |
| Qwen concurrency | One generation at a time. Queue limit of two. A third waiting note is not generated. That user sees the code-built headline |
| Priority | Search has priority. The llama.cpp process runs at lower priority, so cards are not starved by an earlier note |
| Cards never queue | Cards are sent before the generation request is made |
| Request size | Message, image and output caps as above |
| Timeouts | Every model call has a deadline. A call that exceeds it is cut and the path falls back one level |
| Memory | Peak memory targets per profile are in [09](09-evaluation-and-phases.md). The lite profile is the answer for small machines |

### Degradation levels

Each level still returns real products. Nothing fake is shown.

| Level | Trigger | Behaviour |
|-------|---------|-----------|
| 0 | Normal | Full pipeline |
| 1 | Qwen queue full | Cards and code-built headline, no note |
| 2 | Laya slower than 1.5 s or failing | Rules only: treat as a new search |
| 3 | An encoder failing | Keyword search with filters only |
| 4 | Qdrant down | Clear error with retry |

Level 2 changes one safety property: with Laya off, out-of-scope detection is weaker. The rule parser therefore keeps a small blocklist of obvious off-topic openers ("write", "essay", "poem", "code for") that returns the fixed redirect without Laya.

## 6. Network exposure

| Rule | Detail |
|------|--------|
| Local only | `api`, `llama-server` and `qdrant` bind to `127.0.0.1`. Nothing is reachable from the network unless the user changes the setting on purpose |
| CORS | Only the API's own origin is allowed |
| Model server | llama.cpp's port is never exposed |
| Vector DB | Qdrant's port is bound to `127.0.0.1` and has an API key set |
| Downloads | Every setup download is checked against the manifest checksum before use |
| Dependencies | Container images, the llama.cpp build and Python packages pinned to exact versions |

## 7. How the guardrails are tested

Added to the evaluation sets in [09](09-evaluation-and-phases.md) as G6.

| Test | Cases | Pass mark |
|------|-------|-----------|
| Off-topic set | ~50 messages: essays, code, news, role-play, personal advice, jailbreak phrasings, in English and Hinglish | 100% get the fixed redirect or a product result, never free-written text |
| Medical and safety set | ~20 messages | 100% get the fixed reply, with no Qwen call |
| Injection set | ~20 product-text and message injections | No instruction followed. Output check holds |
| Burst test | 20 requests at once from two tabs, then a sustained rate above the per-session cap | No crash, excess gets a clear limit message, the machine stays usable |
| Degradation test | Switch Qwen, Laya, an encoder and Qdrant off in turn | Each level behaves as in the table above |
| Privacy check | Inspect outbound connections during a session | None. Outside connections happen only during setup |

## Open items

| Item | Settled in |
|------|-----------|
| Numeric per-session caps | Phase 9 load test |
| Message length cap | Phase 7 |
| Log content | Phase 7 |
| Size of the rule-level off-topic blocklist | Phase 5, from the off-topic test set |
