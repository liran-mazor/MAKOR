# SLiM — project instructions

Hebrew-first financial-report QA agent. A small model (Qwen3-4B vs DictaLM-3.0-1.7B) reads TASE filings, calls a sandboxed Python tool for math, and answers in Hebrew with a page/row citation. The claim to prove is near-GPT-5.5 accuracy at a fraction of the $/1K tasks. Roadmap: `README.md`.

This is a public portfolio repo. Every result must survive a skeptical senior reviewer.

## Hard rules

- **Public data only** (MAGNA / Maya). No employer data, ever — not in code, prompts, tests, or examples.
- **Never commit** raw filings, processed data, checkpoints, weights, or `.env`. See `.gitignore`.
- **The held-out eval set is frozen.** Never train on it, tune prompts against it, or peek at failures to fix them. Use the dev split for that. Protocol: `docs/EVAL_PROTOCOL.md`.
- **No number without an error bar and a run ID.** Every reported metric carries a CI (paired bootstrap vs baseline) and a W&B run link.
- **The baseline must be fair.** GPT-5.5 gets the same tool, the same context, and a tuned prompt. A weak baseline invalidates the whole project.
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
docs/         # DECISIONS, EVAL_PROTOCOL, COST_MODEL, REWARD_HACKS, DATA_CARD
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
- Log everything the final report needs, from day one: every RL rollout to gzipped JSONL (synced to a private HF dataset at run end), GPU-hours per checkpoint, per-question eval outputs for every model, and tokens + latency per task. See D3 and D6 in `docs/DECISIONS.md`.

## Working rules

- Before writing code against TRL / vLLM / HF / any library, fetch current docs (context7). These APIs move monthly.
- For AI/RL method choices, verify against current papers (arXiv), and record the decision with its reasoning in `docs/DECISIONS.md`.
- The reward functions and the sandbox get tests *before* they're used in training.
- Log every reward hack found in `docs/REWARD_HACKS.md` as it happens (symptom, example rollout, fix).
- Cost claims follow `docs/COST_MODEL.md`: include GPU $/hr, throughput, and API pricing with the date checked.
- Keep changes surgical. Don't add abstractions until there's a second user.
