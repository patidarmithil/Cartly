# Phase 6: how to use it

Phase 6 is the language layer. After the router has picked a path and the cards are on screen, the writer builds a code-made headline, then asks Qwen (llama.cpp's `llama-server`) for a short note, an answer about a shown product, or a comparison. Every sentence Qwen writes is checked against the facts it was given before it is shown. The router's slow path also uses Qwen once to rewrite an unclear message into a search.

As of 2026-10-22 the code is built and tested against a fake server, but **no Qwen model and no llama.cpp binary are installed**. The steps that need them are in progress.md, "Phase 6 handoff".

Run every command from the project root, in the laptop's main Python.

## Tests (no model needed)

```
python -m pytest backend/tests/test_generate.py -q
```

## Before the first real run

1. **llama.cpp**: there is no VM (2026-10-27); Cartly runs on the laptop. Unpack the Windows release zip (`llama-<build>-bin-win-cpu-x64.zip`) into `tools/llama.cpp/`. Then set `qwen.server.bin` to the binary.
2. **A model**: put the GGUF named under `qwen.candidates.<model>.file` into `models/qwen/` (download it from the repo named next to it).
3. **Settings**: `qwen.model` names the model to serve. `qwen.enabled: false` switches Qwen off; the headline then stands alone.

## Start the server

```
python -X utf8 scripts/qwen/serve.py                      # the configured model
python -X utf8 scripts/qwen/serve.py --model qwen3.5-0.8b
python -X utf8 scripts/qwen/serve.py --print              # show the command only
```

It waits for `/health`, then sends one warm-up request so the fixed prompt opening is in the prompt cache.

## Try it

```
python -X utf8 -m backend.app.generate.writer "jeans for men under 2000" --session build/s6.json
python -X utf8 -m backend.app.generate.writer "compare the first two" --session build/s6.json
```

It prints the router's decision, then the writer's events: `headline`, each checked `note` sentence, and `note_end` (the checked text, what was dropped and why, timings). Qdrant must be up for searches (`python phase4/run.py up`).

## Measure

```
python -I -X utf8 scripts/generate/build_g4.py           # rebuild G4 (only after a deliberate change)
python -X utf8 eval/qwen_g4.py --name qwen3-0.6b         # faithfulness and format on G4
python -X utf8 eval/qwen_bench.py --machine vm           # the docs/07 speed table, every candidate on disk
```

Outputs go to `data/eval/qwen/`. Read `<name>_read.md` by eye: the automatic check knows numbers, brands, lexicon features, colours, materials and claim words, but not every possible made-up feature.

## Where things are

| Part | File |
|---|---|
| Fixed opening, task messages, rewrite schema | `backend/app/generate/prompts.py` |
| llama-server client | `backend/app/generate/llm.py` |
| Facts lines and the restated need | `backend/app/generate/facts.py` |
| Output and format check | `backend/app/generate/check.py` |
| Code-built headline | `backend/app/generate/headline.py` |
| Response cache, generation queue | `backend/app/generate/cache.py` |
| Writer (events, skip rules, rewrite) | `backend/app/generate/writer.py` |
| Settings | `config/settings.yaml` → `qwen` |
