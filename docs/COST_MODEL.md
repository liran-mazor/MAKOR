# Cost model

How "$/1K tasks" is computed for each side. Every price carries the date it was checked. A **task** is one question answered end to end: all turns, tool calls and retrieval.

## Self-hosted (SLiM)

```
$/1K tasks = GPU $/hr × 1000 / (tasks per hour at the latency SLO)
```

- **Throughput:** `vllm bench serve`, replaying **real agent traces** from the eval, not synthetic prompts.
- Report tasks/hr at the highest concurrency where p95 end-to-end task latency still meets the SLO ("goodput").
- SLO: _TBD in phase 6_.
- Include the cost of the retrieval and sandbox compute.

## API (GPT-5.5)

```
$/1K tasks = 1000 × mean over tasks of Σ over turns
             (uncached_in × P_in + cached_in × P_cached + out × P_out) / 1M
```

- Output tokens **include hidden reasoning tokens**.
- Report both **list price** and **best case** (prompt caching + Batch API). Batch is valid only for offline use.

## Prices

| Item | Price | Source | Checked |
|---|---|---|---|
| GPT-5.5 input | $5.00 / 1M | OpenAI model page | 2026-09-27 (via research; re-verify in phase 6) |
| GPT-5.5 cached input | $0.50 / 1M | OpenAI model page | 2026-09-27 (via research; re-verify in phase 6) |
| GPT-5.5 output | $30.00 / 1M | OpenAI model page | 2026-09-27 (via research; re-verify in phase 6) |
| Batch discount | 50% (stacking with caching unverified) | secondary sources | unverified |
| H100 rental | _TBD_ | _provider_ | _date_ |

## Training cost (reported separately, not in $/1K)

| Item | Estimate | Status |
|---|---|---|
| SFT, per model | a few $ | rough |
| One RL run, Qwen3-4B + LoRA, 1×H100 | $30–60 | rough, not benchmarked |
| Full plan (both models + scaling runs) | $500–800 | rough |

Replace every estimate with the measured value and its W&B run.
