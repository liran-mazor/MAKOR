# SFT teacher run (phase 5 step 4) — plan

Qwen3.6-27B (D27 contest winner) solves the 8,079 SFT practice questions through the frozen harness. The correct episodes are kept. Each kept turn is re-scored by the teacher in the student's (Qwen3.5-4B) chat template, with top-k logprobs stored for logit distillation.

- Code: `src/slim/train/sft_teacher.py`. Config: `configs/sft/teacher.yaml`. Pod: `runs/runpod/sft_teacher.sh`. Tests: `tests/test_sft_teacher.py`.
- The design choices (per-turn examples, history without thinking, clean target turns, unit mapping) are in the module docstring.

## Setup

- **Harness:** the D27 contest setup (b512 thinking cap, max 12 turns, the model card's sampling), but with paper 1's frozen search, not the contest's grep: the D67 embedder plus BM25, and the D70 0.6B reranker reading the top 20. The pool's 15 reports are encoded on the pod first. The reranker takes 8% of the H100 and the query embedder about 2.5 GB; the teacher gets 0.84. The model is served by vLLM 0.34.0 in bf16 (the contest used OpenRouter fp8).
- **Pages:** the pool's 15 training reports only (`stage`, 6,119 pages). Held-out reports are refused by an assert.
- **Keep:** the harness grade, `grade()` with its TOL. The pool's free-form units are mapped onto the scorer's words (percent → %, million NIS → מיליוני ש"ח). Unanswerable questions count only if the teacher abstains. Keep rates are reported by type and by writer, and for `direction_checked=false`. So is the keep count if a supported citation is also required.
- **Score:** one vLLM request per target turn, with `prompt_logprobs=k` and `prompt_logprob_start=len(prompt)-1`. Only the target rows are computed and returned (vLLM 0.34 `SamplingParams`, checked in the v0.34.0 source). `max_logprobs=k`, `flat_logprobs=True`. Prefix caching lets one episode's turns share their history (Mamba `align` mode for the hybrid layers). On the first group, the cached and uncached results are compared. If top-1 agreement is below 0.98, the cache is switched off.
- **k = 64:** the teacher samples from its top 20 (top_k 20), so 64 covers that support with 3× headroom. The contest's 20–64 range ends there. 100 would cost +56% storage for tail mass that is already tiny. The run reports the mean and p99 tail mass (1 − Σ top-k) and how often the target token falls in the top k, so k is checked after the fact. Top-k KD is biased by the missing tail ("Sparse Logit Sampling: Accelerating Knowledge Distillation in LLMs", arXiv 2503.16870). The trainer can treat the tail as one bucket.

## Size

Measured on the 165 contest episodes (Qwen3.6-27B, dev):

| Per episode | Mean | p95 / max |
|---|---|---|
| History without thinking (student template, tokens) | 10,859 | 26,699 / 36,454 |
| Prompt tokens summed over turns | 50,776 | — |
| Output tokens (thinking + actions) | 3,109 | 9,686 max |

- **Expected keep:** ~70%, about 5,600 episodes. On answerable dev questions the contest scored ~80% (92/115). On unanswerable ones it scored 46% (23/50), and the pool is 30% unanswerable.
- **Storage:** 394 B per target token at k = 64 (int32 ids and fp16 logprobs, plus the target token, its logprob and rank). That is about 15.7M rows, **≈ 6.2 GB**. At k = 100 it would be ≈ 9.7 GB; at k = 20, ≈ 2.1 GB. The episodes JSONL is about 0.4 GB.

## GPU, hours, $

The 27B model is 55.6 GB in bf16, so it fits on one 80 GB GPU. Only 16 of its 64 layers use full attention (64 KB of KV per token), which leaves room for about 230K tokens of KV, or ~28 concurrent episodes. The throughput numbers below are **estimates, not measured**: prefill at 40–45% MFU, and decode bound by memory bandwidth.

| Step | Tokens | H100 SXM | A100 SXM |
|---|---|---|---|
| Generate: prefill, prefix-cached | 88M (8,079 × 10.9K) | ~3.4 h | ~9.8 h |
| Generate: decode | 25M | ~6.3 h | ~10 h |
| Score: prefix-cached | 78M (5,600 × ~14K) | ~3 h | ~8.7 h |
| Setup: env, 56 GB weights, two engine starts | — | ~0.75 h | ~0.75 h |

- **Run on H100 SXM Community instead (2026-12-10):** no Community H200 was free, and time is not the constraint, so the run takes the H100 at ~15–18 h (≈ $40–48, estimate) with the gate raised to 20 h.
- **First pick 2026-12-10: H200, Community ($3.59/h, RunPod GraphQL 2026-12-10), about 9–11 h, ≈ $32–40 (estimate).** With the search models on the same GPU, an H100 leaves the teacher KV for only ~13 concurrent episodes, which would push the run to ~15–18 h (≈ $40–48) and near the 16 h gate. The H200 has 141 GB and ~1.4× the memory bandwidth, so it costs about the same and runs with room to spare.
- **H100 SXM, Community ($2.69/h, RunPod GraphQL 2026-12-09), grep-search estimate:** ~11–14 h, **≈ $30–38** (Secure $4.39/h: ≈ $48–61). This was the default before the search change.
- **A100 SXM, Community ($1.39/h):** ~26–30 h, ≈ $36–42. It costs about the same but takes twice as long. It needs `MAX_H=36`, and its generation alone would trip the 16 h gate.
- **If prefix caching fails on the hybrid model:** prefill grows ~4.7× (410M tokens in generation, ~300M in scoring), to ~33 h ≈ $90 on an H100. The gate below catches this early.
- **OpenRouter instead, for generation only:** at the contest's $1.93 per 165 questions, that is ≈ $95 plus GPU scoring, with fp8 generation and bf16 scoring. So the GPU is cheaper.
- The first 250 episodes give the measured rate. It goes to `episodes/meta-*.json` and then to COST_MODEL.

## Failure modes and guards

- **Throughput far below the estimate:** after 250 episodes, `generate` projects the full run. If it exceeds `max_hours` (16), the job stops with exit 2, the shards are kept, and the pod removes itself.
- **Pod dies, laptop dies, or SSH drops:** the job runs detached (`setsid nohup`). Each closed shard (250 episodes) is pushed to HF at once, so at most one open shard is lost. An on-pod backstop removes the pod at MAX_H + 15 min. `terminateAfter` is not relied on.
- **vLLM hang:** `harness_job._Watchdog`. If no record arrives for 20 min, it dumps the stacks, stops the servers and exits. `pkill` runs after each step.
- **An episode over max_len (65,536), or another HTTP error:** the episode is written as `failed` and counted as lost in the keep report. It is not retried, so a resume does not loop on it.
- **Prefix cache gives wrong logprobs:** the self-check on the first group switches the cache off.
- **Template drift:** `turns()` asserts that each render is exactly prompt + target. A tool call whose arguments are not valid JSON makes its episode unrenderable; it is dropped and counted.
- **Tokenizer mismatch:** `score` asserts that the teacher's and student's vocabularies are identical before loading the engine.

## Resume

Rerun `bash runs/runpod/sft_teacher.sh` (`STEPS="score"` to redo only the scoring). The new pod pulls `episodes/` and `scores/` from HF. `generate` skips every id it already has, including lost ones. `score` skips shards that are already pushed.

## Where things go

- **Private HF dataset `LiranMazor/makor-sft-teacher`, under `sft-teacher-v1/`:**
  - `episodes/part-NNNN.jsonl` (full message logs with the teacher's thinking, grades, tokens)
  - `episodes/meta-*.json` (rate, tokens, GPU, commit)
  - `train_ids.txt` (the SFT set: right number and supported citation), `kept_ids.txt` (every right-number episode, all scored, for the number-only comparison) and `keep_report.json` (incl. `right_number_bad_cite`)
  - `scores/part-NNNN.npz` + `.index.jsonl` (id, turn, prompt length, hash of the prompt ids)
  - `logs/`
- **Laptop:** `data/processed/sft_teacher/sft-teacher-v1/` (logs and keep report), then `report --wandb` to W&B `makor-sft` (keep rates, token totals, GPU time, tail mass).

## Open decisions

- Decided 2026-12-09: the SFT set requires a supported citation (`require_cited_ok: true`). Right-number episodes with a bad citation are still scored, for the number-only comparison (EVAL_PROTOCOL exploratory tests).
- Decided 2026-12-10: target turns are `clean` (`targets: clean`). These are tool-call turns whose results contain no error and no rejected answer. Prose turns and failed calls stay in the history but are not trained on.
- Decided 2026-12-10: search is paper 1's frozen stack (D67, D70), so SFT trains on the same tool every stage is evaluated with. Grep, the contest's search, would have made training and test tools differ. Caveat: the embedder was trained on these 2024 reports (never on dev or test questions), so search may work a little better on the pool than on dev.
- GPU: H100 Community by default; the fallbacks are A100 SXM or H200 ($3.59/h, 141 GB, more episodes at once).
