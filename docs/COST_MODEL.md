# Cost model

How "$/1K tasks" is computed for each side. Every price carries the date it was checked. A **task** is one question answered end to end: all turns, tool calls and retrieval.

## Self-hosted (SLiM)

```
$/1K tasks = GPU $/hr × 1000 / (tasks per hour at the latency SLO)
```

- **Throughput:** `vllm bench serve`, replaying **real agent traces** from the eval, not synthetic prompts.
- Report tasks/hr at the highest concurrency where p95 end-to-end task latency still meets the SLO ("goodput").
- SLO: _TBD in phase 7_.
- Include the cost of the retrieval and sandbox compute.

## API (GPT-5.5)

```
$/1K tasks = 1000 × mean over tasks of Σ over turns
             (uncached_in × P_in + cached_in × P_cached + out × P_out) / 1M
```

- Output tokens **include hidden reasoning tokens**.
- Reported as **one table at list price**, from logged tokens (D38). The runs themselves are paid on the Flex tier.

## Prices

| Item | Price | Source | Checked |
|---|---|---|---|
| GPT-5.5 input (`gpt-5.5-2026-04-23`) | $5.00 / 1M | OpenAI pricing page | 2026-11-16 |
| GPT-5.5 cached input | $0.50 / 1M | OpenAI pricing page | 2026-11-16 |
| GPT-5.5 output | $30.00 / 1M | OpenAI pricing page | 2026-11-16 |
| Flex and Batch | half of list | OpenAI pricing page | 2026-11-16 |
| H100 rental | _TBD_ | _provider_ | _date_ |

## Training cost (reported separately, not in $/1K)

| Item | Estimate | Status |
|---|---|---|
| SFT, per model | a few $ | rough |
| One RL run, Qwen3-4B + LoRA, 1×H100 | $30–60 | rough, not benchmarked |
| Full plan (both models + scaling runs) | $500–800 | rough |
| Lifecycle rungs added by D17 (continued pretraining, teacher data, extra SFT, serving load tests) | $110–240 | rough |
| GPT-5.5 reference (D38): dev slice, one prompt check, test once, faithfulness set once; ~1,100 runs on Flex at ~$0.09 each (~8 turns, ~36K input 80% cached, ~4K output per run) | ~$90 (range $50–170) | rough; re-measure tokens on the slice. The old $150–250 line covers it. The previous competitor plan (~5,800 runs) was ~$500 Flex / $1,000 list, plus ~$200 for the full-filing row |
| Paper 2 playbook study (D40): GPT-5.5 writing from the small model's traces, A3's GPT-5.5 runs on the practice pool, and the small model's runs each round | _TBD_ | not estimated: rounds and pool size not set |

Replace every estimate with the measured value and its W&B run.

## Budget

Hard cap: **$1,200** total, all GPU rental and API spend, failed runs included (set 2026-10-01). Billing alerts at 50% ($600) and 80% ($960) on every provider. Hitting 80% means pausing to re-plan before the next run, not after it.
