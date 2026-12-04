# MAKOR — project instructions (formerly SLiM; the Python package is still `slim`)

Hebrew-first financial-report QA agent. A small model (Qwen3.5-4B leads; DictaLM is out, D54) reads TASE filings, calls a sandboxed Python tool for math, and answers in Hebrew with a page/row citation. Two papers, one claim each (D40). Paper 1's research question (D33): do small tool-using agents actually read what they cite, and does training change that? A probe and activation patching on the SFT and GRPO checkpoints test it inside the model (D35), and steering tests whether faithfulness can be pushed back in (D37). Paper 2 is the Hebrew search-stack study (D65): does training the embedder and the reranker each help, and do the gains add up? Accuracy and faithfulness are reported for every stage, with GPT-5.5 as a reference point (D38). Roadmap: `README.md`; open questions: `docs/OPEN_QUESTIONS.md`.

This is a public portfolio repo. Every result must survive a skeptical senior reviewer.

## Hard rules

- **Public data only** (MAGNA / Maya). Nothing non-public, ever — not in code, prompts, tests, or examples.
- **Never commit** raw filings, processed data, checkpoints, weights, or `.env`. See `.gitignore`.
- **The held-out eval set is frozen.** Never train on it, tune prompts against it, or peek at failures to fix them. Use the dev split for that. Protocol: `docs/EVAL_PROTOCOL.md`.
- **No number without an error bar and a run ID.** Every reported metric carries a CI (paired bootstrap vs baseline) and a W&B run link.
- **The frontier model is a reference, not a competitor (D38, D53).** It is the strongest frontier model at the final eval, picked ~Feb 2027; GPT-5.5 stands in for dev checks until then. It runs through the same frozen harness, tool and context as every model, with one logged prompt check on dev and no tuning race.
- **The sandbox is a security boundary.** Model-generated code never runs outside it. Add a test for every new escape path.

## Layout

```
src/slim/
  data/       # MAGNA scraping, PDF/table parsing, QA generation
  sandbox/    # isolated Python tool execution
  rewards/    # answer + citation + format rewards (pure functions, unit-tested)
  train/      # SFT + GRPO
  eval/       # harness, baselines, stats
configs/      # one YAML per run: <model>/{sft,grpo}.yaml
runs/         # shell entrypoints: sft.sh, grpo.sh, eval.sh, bench.sh
tests/        # CPU-only; rewards, sandbox, parsers
docs/         # DECISIONS (index) + decisions/D<n>.md, OPEN_QUESTIONS, RELATED_WORK, EVAL_PROTOCOL, COST_MODEL, REWARD_HACKS, DATA_CARD, FINDINGS, notes/ (plans and research notes the decisions link to)
results/      # final tables + W&B links (small, committed)
data/         # local artifacts only (gitignored raw/processed)
```

Importable code goes in `src/slim/`. Config and entrypoints stay outside it. A run is `config + commit SHA`. Don't hardcode hyperparameters in code.

## Stack & commands

- Python via **uv** (`pyproject.toml` + `uv.lock`). Add deps with `uv add`, never `pip install`.
- Lint/format: `uv run ruff check --fix . && uv run ruff format .` (also enforced by pre-commit)
- Tests: `uv run pytest`
- Training runs on rented cloud GPUs. The dev machine is Windows, so scripts in `runs/` must be POSIX `bash` and run on Linux.
- Tracking: W&B. Log the config, commit SHA, and seed on every run.
- **Every run with numbers goes to W&B, in every phase** (harness evals, search, training, quantization, serving benchmarks): stream it live from inside the job when the job supports it, otherwise run `python -m slim.eval.track` right after it ends (idempotent; also syncs run records to the private HF dataset). Before calling a run done, check it shows up in W&B. Pass/fail test suites (sandbox escape tests) are not runs; their record is the test output in git and the decision note.
- Log everything the final report needs, from day one: every RL rollout to gzipped JSONL (synced to a private HF dataset at run end), GPU-hours per checkpoint, per-question eval outputs for every model, and tokens + latency per task. See D3 and D6 in `docs/DECISIONS.md`.

## Working rules

- **The experiment is the product.** When choosing between options, a choice wins if it makes the result hold up for a skeptical reviewer, not if it makes a better product.
- Before writing code against TRL / vLLM / HF / any library, fetch current docs (context7). These APIs move monthly.
- For AI/RL method choices, verify against current papers (arXiv), and record the decision with its reasoning in `docs/DECISIONS.md`.
- The reward functions and the sandbox get tests *before* they're used in training.
- Cost claims follow `docs/COST_MODEL.md`: include GPU $/hr, throughput, and API pricing with the date checked.
- Keep changes surgical. Don't add abstractions until there's a second user.
- **Keep the docs in sync as the session goes, without being asked.** In the same turn as the change, and say in one line which files changed:
  - a decision, scope, date or name → `DECISIONS.md` and its `decisions/D<n>.md`, plus `README.md`, `EVAL_PROTOCOL.md` or `DATA_CARD.md` wherever they mention it
  - an open question opens or closes → `OPEN_QUESTIONS.md`
  - new data, or a change to how data is made → `DATA_CARD.md`
  - a cost or price → `COST_MODEL.md`
  - a reward hack → `REWARD_HACKS.md` (symptom, example rollout, fix)
  - a story behind a number → `FINDINGS.md` (see the next rule)
  - a paper → `RELATED_WORK.md` (only then)
  - a run with numbers → W&B (see Stack)
  - a finished step or milestone → the Progress tab of Liran's AI Notebook (location in his global CLAUDE.md; republish it): bold step name and one or two plain sentences with the headline number, e.g. "Claude Sonnet with zoomed crops reads the 307 chart and image pages once. 28 of 30 chart values found, vs 4 for Docling." Steps inside a phase never show a date; only phases do. When a phase's last step is done, mark the phase done (green, start – end date) and the next phase in progress (gold, "start date – now"), in the same publish.
- **Find the story behind the numbers.** When a result has a surprising pattern or a telling example behind it (e.g. the cell-edit test, where the model found the edited value on another page), stop and discuss it with Liran before moving on, then log it in `docs/FINDINGS.md`. These stories answer "what did you find out along the way?".
- **Flag possible novelty.** When a finding or side-observation looks like something nobody has published (check arXiv before claiming), tell Liran in one line so he can decide whether to investigate it. That is where the project can stand out.
