# Cost model

How "$/1K tasks" is computed for each side. Every price carries the date it was checked. A **task** is one question answered end to end: all turns, tool calls and retrieval.

## Self-hosted (MAKOR)

```
$/1K tasks = GPU $/hr × 1000 / (tasks per hour at the latency SLO)
```

- **Throughput:** `vllm bench serve`, replaying **real agent traces** from the eval, not synthetic prompts.
- Report tasks/hr at the highest concurrency where p95 end-to-end task latency still meets the SLO ("goodput").
- SLO: _TBD in phase 7_.
- Include the cost of the retrieval and sandbox compute.

## API (the frontier model, D53; GPT-5.5 prices until the pick)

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
| Claude Sonnet 5.5 (vision at ingestion, D47) | $2 / $10 per 1M in / out | Anthropic pricing | 2026-11-19 |
| Claude Haiku 5.5 (context lines, D39) | $0.10 / $0.50 per 1M in / out; Batch API half | Anthropic pricing | 2026-11-19 |
| L40S 48 GB, RunPod (harness jobs from 2026-11-24; `runs/runpod/harness.sh`) | $1.09/hr Secure, $0.79/hr Community | RunPod GraphQL `gpuTypes` | 2026-11-23 |
| L40S 48 GB, Modal (harness jobs up to the D64 thinking sweep) | ~$1.95/hr; $30/month plan credit | Modal pricing (not re-checked) | 2026-11-23 |
| H100 rental | _TBD_ | _provider_ | _date_ |

## Training cost (reported separately, not in $/1K)

| Item | Estimate | Status |
|---|---|---|
| SFT, per model | a few $ | rough |
| One RL run, Qwen3-4B + LoRA, 1×H100 | $30–60 | rough, not benchmarked |
| Full plan (both models + scaling runs) | $500–800 | rough |
| Extra seeds (Q2, D62): 3 arms × 2 seeds / × 3 seeds, each with its own SFT seed, plus scoring each extra checkpoint | $110–200 / $215–395 | rough; decide after the first RL run is metered. The high end of 3 × 3 can pass the $1,200 cap |
| Lifecycle rungs added by D17 (continued pretraining, teacher data, extra SFT, serving load tests) | $110–240 | rough |
| Frontier reference (D38, D53; estimate at GPT-5.5 prices): dev slice, one prompt check, test once, faithfulness set once; ~1,100 runs on Flex at ~$0.09 each (~8 turns, ~36K input 80% cached, ~4K output per run) | ~$90 (range $50–170) | rough; re-measure tokens on the slice. The old $150–250 line covers it. The previous competitor plan (~5,800 runs) was ~$500 Flex / $1,000 list, plus ~$200 for the full-filing row |
| Context lines (D39): Claude Haiku 5.5, one per page for 5,116 pages, Batch API, once, cached | ~$0.5–1 | rough, ~2K input tokens a page; a one-off, not in $/1K |
| Search reranker (D49): Qwen3-Reranker-4B on a free Kaggle T4 | $0; ~54 s per question over 50 pages (2,420 s for 45 dev questions) | measured 2026-11-20; too slow for RL rollouts as is, see D50 |
| Reranker fine-tune (D50): 1,003 questions written by Claude Haiku subagents, then LoRA on Qwen3-Reranker-0.6B, 3 folds + a full model, free Kaggle T4 | $0; 7.4 T4-hours; 7.5 s per question at search time | measured 2026-11-20; missed the bar (0.69 vs 0.76 hit@10) |
| Reranker step 9 (D65): targeted vs random extra questions, 6 LoRA runs of Qwen3-Reranker-0.6B + untuned-4B teacher scoring, RunPod 3× A100 SXM at $6.57/hr | ≈ $30 (4.6 h pod); ~93 min training per run on one A100, 6 GB VRAM used of 80 | measured 2026-11-25; H100 not needed |
| Embedder step 10 (D65): data curve, 6 runs of BGE-M3 recipe b on 25%/50% of the questions, RunPod 1× RTX PRO 6000 at $2.69/hr | ≈ $5 (6,743 s pod); ~12 min (25%) to ~23 min (50%) training per run | measured 2026-11-25 |
| Industry benchmark (D65): open models on RunPod 1x GPU at $2.19/hr (6,871 s pod) + Gemini Embedding 2 (prepay) + Cohere embed/rerank v5.0 pro (prod key) | ≈ $4.2 pod + ≤ ₪15 Gemini prepay + Cohere API (check dashboard) | 2026-11-25; OpenAI text-embedding-3-large ≈ $0.40 estimated ($0.13/M tokens), from $5 prepay |
| End-to-end test (D73): 2 arms × 200 dev questions × 3 samples, Modal L40S at ~$1.95/hr, ~1.1 h each incl. start | ≈ $4.5 (+ < $1 of RunPod pods that failed the jail check) | 2026-11-26; ~18 min per 200-question sample at 24 workers |
| End-to-end commercial arm (D73): Gemini page vectors for 11,300 dev pages + 200 questions × 3 samples on Modal L40S | ≈ ₪7 Gemini (prepay, $0.20/M tokens) + ≈ $1.5 Modal + a few cents Cohere | 2026-11-26; 45 min incl. start |
| Error analysis and query-style check (D65, D73): Modal L40S, 115 dev questions | ≈ $1 Modal + cents of Gemini/Cohere | 2026-11-26 |
| Sealed final test (D77): search job (8 first stages, 8 rerankers, 615 questions) + 3 agent arms × 711 questions × 3 samples, Modal L40S at ~$1.95/hr | ≈ $25 Modal (≈ 13 GPU-hours, estimated from job times) + cents of Gemini/Cohere/Voyage | 2026-11-28; agent arms ~2.1 h each in parallel |
| Cohere rerank check (D50 note): 3 models x 45 questions, trial key | $0 | measured 2026-11-20; a reference only, not in the harness |
| Ingestion vision (D47): Claude Sonnet 5.5 with zoom crops on 307 chart and image-only pages, once, cached | ~$12 at API prices; $0 marginal (run on a Claude subscription) | rough, from subagent token counts (~14K tokens a page); a one-off, not in $/1K |
| New filing `phoenixfin_2026_Q2` (221 pages): Docling 2.140.0 parse on the laptop CPU (Kaggle GPU queue stalled; that kernel was cancelled unrun) + the D47 vision pass on its 36 chart pages | $0; 1,911 s parse (8.6 s a page); vision ~$1.5 at API prices, $0 marginal (subscription subagents, ~610K tokens over 36 pages) | measured 2026-11-23; a one-off, not in $/1K |
| Paper 2 playbook study (D40): the frontier model writing from the small model's traces, A3's frontier-model runs on the practice pool, and the small model's runs each round | _TBD_ | not estimated: rounds and pool size not set |

Replace every estimate with the measured value and its W&B run.

## Budget

Hard cap: **$1,200** total, all GPU rental and API spend, failed runs included (set 2026-10-01). Billing alerts at 50% ($600) and 80% ($960) on every provider. Hitting 80% means pausing to re-plan before the next run, not after it.
