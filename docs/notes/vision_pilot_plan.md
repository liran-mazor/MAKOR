# Vision retriever LoRA pilots: plan (exploratory, held-out), written 2026-12-03 before training

**Question.** Off-the-shelf page-image retrievers score 12.5–19.9% r@10 on the held-out split
(`docs/notes/vision_search_plan.md`, FINDINGS top entry) vs 68.2% for the untrained text hybrid and
83.3% for MAKOR-Embed. Does a LoRA trained on our own Hebrew training pairs fix page-image search?
This answers the reviewer point in the Hebrew page-image novelty check in `docs/RELATED_WORK.md` (paper-3 section): an off-the-shelf
visual model vs a trained text embedder is not like for like.

## Pilots

| | A | B |
|---|---|---|
| model | `Qwen/Qwen3-VL-Embedding-2B` (already a retriever) | `Qwen/Qwen3.5-4B` (our agent's base; image-text-to-text) |
| where | Kaggle T4 (16 GB, sm75) | Modal, one L40S (A100 only if L40S cannot fit) |
| precision | base fp16, LoRA weights fp32, fp16 autocast + GradScaler (no bf16 on T4) | base bf16, LoRA weights fp32, bf16 autocast, no scaler, no 4-bit |
| baselines scored | untrained 2B (same code, step 0) | untrained 4B (same code, step 0), required |
| cost | free | cap $15 (estimate from a smoke run first; stop if the estimate passes $15) |

B was moved from Kaggle to Modal (Liran, 2026-12-03) before any training: bf16 instead of 4-bit
QLoRA. Every other setting below is shared by A and B.

## Recipe (one fixed recipe, seed 0, no tuning on held-out)

- **Encoding** (the Qwen3-VL-Embedding card's format, its `scripts/qwen3_vl_embedding.py`): a chat
  with a system instruction and one user turn, then `<|im_start|>assistant\n`; the vector is the
  last token's final hidden state, L2-normalised, cosine score. Queries: instruction
  "Retrieve relevant documents for the query." (the card's retrieval prompt, as in the 8B row);
  pages: image only, default instruction "Represent the user's input.". B uses the identical
  text format through its own chat template (no thinking block; the string is built the same
  way), so B's untrained row is "last-token pooling of a chat LM", a weak but honest baseline.
- **Resolution:** pages rendered with pymupdf at 150 DPI (as in `slim.eval.vision_search`), then
  resized with `qwen_vl_utils.smart_resize` (factor 32) to at most **1,048,576 px = 1,024 visual
  tokens** (A4 ≈ 864 × 1,216 px, ≈ 105 DPI). Same cap for training and eval, both models. This is
  lower than the 8B rows' 1,843,200 (memory on a T4); fixed now, not tuned.
- **Loss:** InfoNCE, cosine / τ with **τ = 0.02** (VLM2Vec, GME; the Qwen3-VL-Embedding report
  (arXiv 2601.04720) uses InfoNCE with in-batch and hard negatives but does not print τ). Each
  query is scored against every page in the batch: the 8 positives and 8 hard negatives. A page
  that is a gold page of the query (two-page questions, or two questions sharing a page) is
  masked out as a negative (the report's false-negative mask m_ij).
- **Batches:** 8 questions per step, all from one training report (in-batch negatives are pages of
  the same report, as in the eval, which searches inside one report). Each question brings one
  gold page (drawn at random from its `positives` each epoch) and one hard negative.
- **Hard negatives:** `data/processed/rerank_train_negs.jsonl` (D52): per (question, gold page),
  up to 15 text-mined negatives from the hybrid top 50, already filtered (no page printing a gold
  value; positive-aware filter < 0.95 × the gold page's 4B score). One drawn at random from the
  5 hardest per step. Train ids only (checked: all 3,398 groups are `held_out=false`).
- **LoRA:** rank 32, alpha 32 (the Qwen3-VL-Embedding repo's LoRA config), dropout 0.05, on the
  language model's linear layers only (attention, MLP; for B also the Gated DeltaNet projections);
  vision tower and merger frozen. Gradient checkpointing (non-reentrant).
- **Optimiser:** AdamW, LR 1e-4, weight decay 0.01, 5% linear warmup then linear decay to 0,
  grad-norm clip 1.0.
- **Epochs:** 2 over the 2,234 training questions (15 reports) ≈ 2 × 280 = 560 steps.
  Query max length 512 tokens.
- **Seed** 0 (Python, NumPy, torch; batch order and negative draws from it).
- **Checkpointing:** LoRA + optimiser + scaler + step every 50 steps; a rerun resumes from the
  last one. Training stops at 10 h of wall time on Kaggle (the 12 h limit) and goes to eval.
- **No mini-validation planned.** If a sanity check is ever needed it uses 2 training reports
  (altshuler, libra) as a mini-validation, never held-out; any such change is written here first.
- **NaN policy:** a non-finite loss is skipped by GradScaler (A); more than 5% skipped steps, or
  any non-finite eval vector, is reported as a failure, not patched.

## Eval (identical to the earlier vision rows)

The 504 held-out questions (`held_out=true` in `rerank_train_v2.jsonl`; jerusalem, ayalon,
meitav 2024 FY; 1,193 pages). Each question ranks every page of its own report; top 100 saved
as `ranked.json.gz` in `slim.eval.vision_search` format and scored by `vision_search.report`:
r@10 (primary), r@20, nDCG@10, report-clustered paired bootstrap (10,000 draws, seed 0) vs the
five text rows, plus the top-1 hub share. The untrained 8B vision rows are compared from their
saved rankings. Nothing under `data/processed/test/` is read.

## Gate (fixed now)

Per pilot, on held-out r@10 (point estimate): **go** ≥ 0.682 (the untrained text hybrid);
**promising** ≥ 0.40; else **no-go**.

## Logging

Outputs pulled to `data/processed/vision_pilot/<name>/`. W&B project `makor-search`, tags
exploratory, held-out, vision, pilot; config with commit SHA (+ dirty flag), seed, GPU type,
GPU-hours, per-step loss, skipped steps. Kaggle has no W&B secret attached, so both pilots log
from the pulled outputs right after the run (`python -m slim.train.vision_lora wandb NAME`).

## Caveat

Held-out is where the text training runs were reported and in practice chosen (D52/D65); the
pilots use one recipe fixed here and never look at held-out before their single final eval.

## Before training: smoke results and two fixes (2026-12-03)

- **Patch embedding as a matmul.** The first B smoke ran at ~20 s per page: torch 2.9.1's cuDNN
  Conv3d for the Qwen-VL patch embedding (kernel = stride, so it is one matmul) took 82 s for 4
  pages in bf16 on the L40S. `vision_lora.patch_embed_as_matmul` runs the same weights as
  `F.linear` (max |diff| 0.016 in bf16, rounding; unit test checks equality in fp32): 0.00 s.
  Applied to both pilots, train and eval. Not a recipe change.
- **B cost estimate from the second smoke** (6 steps, L40S, bf16, batch 8 + 16 pages): ~8 s per
  warm step, 17.3 GB peak, occasional ~25 s steps when a new page shape compiles. 560 steps
  ≈ 1.4 h + two held-out evals (~10 min each) + load/render ≈ 2.2 h ≈ $6.5 (L40S $1.95/h plus
  4 CPU and 24 GB RAM). Already spent on smokes and the profiling: ≈ $4.8. So `stop_h` = 2.3
  (hard job wall 3.3 h, worst case ≈ $9.6), keeping the total under $15.
- **A smoke** (Kaggle T4, torch 2.11, fp16): ~28 s per step, 11.3 GB peak; GradScaler skipped the
  first 3 steps (its usual scale search from 65,536; losses finite), then none. 560 steps
  ≈ 4.4 h + two evals, inside the 12 h session; no change to the recipe.
