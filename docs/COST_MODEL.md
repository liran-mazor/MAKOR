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
| A100 SXM 80 GB, RunPod Community (rewrite bake-off) | $1.39/hr (A100 PCIe 80 GB $1.19/hr; Community A100 often out of stock) | RunPod GraphQL `gpuTypes` + pod `costPerHr` | 2026-12-02 |
| Claude Opus 5.5 | $4 / $20 per 1M in / out; Batch API half; thinking can't be turned off (billed as output) | claude-api skill model table | 2026-12-02 |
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
| Gemma 4 check (D61): 200 dev questions × 3 + cell-edit × 3, RunPod L40S Secure at $1.09/hr | ≈ $6.4 (21,156 s pod) + ≈ $0.5 of smoke and failed-start pods | 2026-12-01; ~27–31 min per 200-question sample at 24 workers |
| Synthetic-CPT proof of concept (D79): 597 items written with Claude Opus 5.5 (Batch API), then 4 models × 3 conditions on Kaggle 2×T4 | ≈ $3.60 API + $0 Kaggle (2.2 T4-hours) | 2026-12-01 |
| Continued pretraining (D83): raw ×3, synthetic ×3, placebo ×1, 16 passes of ~10.9M tokens each (reports 8.41M = ~77.5%, general ~22.5%) = ~174M tokens per run, plus D82 decay branches (~24.5M tokens, seed 0 only) | ~$15 per run (~10.8 h), ~$107 for all 7 runs plus the branches, on RunPod A100 SXM 80 GB Community at $1.39/hr | measured 2026-12-02: Qwen3.5-4B-Base full fine-tune, AdamW8bit, seq 4,096, 65,536 tokens per step, grad checkpointing. A100 SXM: 3,787 tokens/s at micro-batch 1, 4,493 with micro-batch 4 + Liger RMSNorm/SwiGLU (W&B makor-cpt `8bb8643b99b0`, peak 53.2 GB; the chosen config); checkpointing off runs out of memory. H100 SXM Secure ($4.39/hr): 7,525 tokens/s at micro-batch 1 (`d798aedacb0f`), ~$0.16 vs ~$0.09 per 1M tokens on the A100. Community H100 had no machines. Smoke + benchmarks ≈ $4.5 (`2f06ad1dcbfe` and 8 bench runs); rewrites are written on free Kaggle T4s (Q20 closed) |
| Rewrite writer bake-off (D79, D83; Q20): 50 dev pages (seed 20261202) × 3 techniques, Qwen3.5-27B and Qwen3.5-9B bf16 in vLLM 0.34.0 on one RunPod A100 SXM Community ($1.39/hr), Claude Opus 5.5 Batch API (effort low) on paraphrase_qa only (the other two techniques would have passed the $5 cap) | ≈ $0.90 pod (2,331 s incl. ~11 min of installs and weight downloads) + $1.89 Anthropic | measured 2026-12-02. Throughput at 256 requests in flight: 27B bf16 590 output tok/s (KV-bound: 19 GiB KV left after 50 GiB of weights), 9B 4,700 tok/s. Full ~4.7M-output-token run, projected: 27B bf16 ≈ 2.2 h ≈ $3.1 (+ ~$0.3 setup), 9B ≈ 0.3 h ≈ $0.4, Opus ≈ $0.028 per call (2,335 output tokens a call incl. thinking vs ~1,150 for Qwen) ≈ $45 for paraphrase_qa alone, ~$150–170 for all three. W&B makor-rewrite group `writer-bakeoff` |
| Cohere rerank check (D50 note): 3 models x 45 questions, trial key | $0 | measured 2026-11-20; a reference only, not in the harness |
| Ingestion vision (D47): Claude Sonnet 5.5 with zoom crops on 307 chart and image-only pages, once, cached | ~$12 at API prices; $0 marginal (run on a Claude subscription) | rough, from subagent token counts (~14K tokens a page); a one-off, not in $/1K |
| New filing `phoenixfin_2026_Q2` (221 pages): Docling 2.140.0 parse on the laptop CPU (Kaggle GPU queue stalled; that kernel was cancelled unrun) + the D47 vision pass on its 36 chart pages | $0; 1,911 s parse (8.6 s a page); vision ~$1.5 at API prices, $0 marginal (subscription subagents, ~610K tokens over 36 pages) | measured 2026-11-23; a one-off, not in $/1K |
| Paper 2 playbook study (D40): the frontier model writing from the small model's traces, A3's frontier-model runs on the practice pool, and the small model's runs each round | _TBD_ | not estimated: rounds and pool size not set |

Replace every estimate with the measured value and its W&B run.

## Budget

Hard cap: **$1,200** total, all GPU rental and API spend, failed runs included (set 2026-10-01). Billing alerts at 50% ($600) and 80% ($960) on every provider. Hitting 80% means pausing to re-plan before the next run, not after it.
