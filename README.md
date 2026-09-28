# SLiM

**S**mall **Li**ran **M**azor — a Hebrew-first financial-report QA agent.

A small model reads TASE company filings (MAGNA), finds the relevant table rows, calls a sandboxed Python tool for the math, and answers in Hebrew with a page/row citation.

## Goal

Within X points of GPT-5.5 on a held-out Hebrew filings set, at a fraction of the cost per 1K tasks, with error bars. X and the test set are fixed in [`docs/EVAL_PROTOCOL.md`](docs/EVAL_PROTOCOL.md) before training.

## Models

- `Qwen3-4B` vs `DictaLM-3.0-1.7B` (Hebrew-native)
- Versions: `SLiM-Fin-1.7B`, `SLiM-Fin-4B`

## Roadmap (target: public report, ~May 2027; dates are estimates, exit criteria are fixed — D13)

| # | Phase | When |
|---|---|---|
| 0 | **Setup:** repo, tooling, eval rules | Sep 2026 (done) |
| 1 | **Data:** MAGNA filings → tables → QA with computed answers; thin end-to-end slice (~50 dev Qs) first; test set frozen ~Jan 15 | Oct 2026–Jan 2027 |
| 2 | **Tools:** sandboxed Python + per-filing search (slice version first) | Oct–Dec 2026 |
| 3 | **Baseline:** both base models and GPT-5.5 through the same harness; gap check on the slice in Nov | Nov 2026, Jan 2027 |
| 4 | **SFT:** tool-call format, both models | Feb 2027 |
| 5 | **RL (GRPO):** multi-turn, capped turns; compute and data scaling curves | Mar–Apr 2027 |
| 6 | **Final eval + cost:** test set once, paired CIs, $/1K tasks, latency | May 2027 |
| 7 | **Report:** wins, losses, reward hacks found | May 2027 |

## Layout

```
src/slim/{data,sandbox,rewards,train,eval}/   importable code
configs/   one YAML per run
runs/      shell entrypoints (Linux)
tests/     CPU-only tests
docs/      DECISIONS, EVAL_PROTOCOL, COST_MODEL, REWARD_HACKS, DATA_CARD
results/   final tables + W&B links
data/      local only, gitignored
```

## Quickstart

```bash
uv sync
uv run pre-commit install
uv run pytest
```

## Data policy

Public data only (MAGNA / Maya). No employer data. Filings are not re-hosted; see [`docs/DATA_CARD.md`](docs/DATA_CARD.md).

## License

Code: [Apache-2.0](LICENSE). Filing data: subject to TASE/MAGNA terms.
