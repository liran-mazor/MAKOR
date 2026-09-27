# Eval protocol

The rules for measuring SLiM against GPT-5.5. They are fixed **before** training, and changes are logged in `DECISIONS.md` with a date.

Status tags: **[locked]** = decided; **[proposed]** = research-backed default, confirmed in the phase noted.

## Splits

- **dev** is for prompt tuning, checkpoint selection, scaling curves and failure analysis. Look at it as much as you like.
- **test** is frozen and run **once**, at the end. No training on it, no prompt tuning against it, no reading its failures to fix them. **[locked]**
- **[proposed, phase 1]** Split by time: the test set uses only filings published after Aug 2026, which is after GPT-5.5's knowledge cutoff (Dec 2025) and after every model's release. Train on pre-2026 filings. Publish a hash of the test set and keep the test set itself private.
- **[proposed, phase 1]** Size: ~300 questions over ≥60 filings, enough to resolve a ~10-point gap:
  - Paired (McNemar) sample size: `n ≈ 7.85 · p_disc / δ²`, where p_disc is the share of questions the two models answer differently and δ is the gap to detect.
  - With p_disc = 0.25 and δ = 0.10: n ≈ 196.
  - Questions from the same filing are correlated, adding a design effect of ~1.4, so n ≈ 275.
- **[locked]** ~10% of test questions are deliberately **unanswerable** from the filing.

## Harness

- **[locked]** The same agent harness for every model: the same tools, the same context and the same turn cap. Only the model changes.
- **[locked]** The GPT-5.5 baseline gets a prompt tuned on **dev**.
- **[proposed, phase 2]** Tools: `search_report` (per-filing retrieval, one chunk per table) + a sandboxed `python` tool.
- **[proposed, phase 3]** Framework: Inspect AI (it handles multi-turn tool loops natively).
- **[proposed, phase 3]** An optional no-tools row for both models, to show what the tools contribute.

## Metrics [locked, see D7]

| Metric | Definition |
|---|---|
| Accuracy | Final numeric answer within relative tolerance (proposed: 0.5%) of gold |
| Citation accuracy | Cited page/row contains the gold value |
| Hallucination rate | A confident wrong answer, or any answer to an unanswerable question |
| $/1K tasks | Per `COST_MODEL.md` |
| Latency | Seconds per task, p50/p95 |
| Tool calls / answer | Mean, and the distribution |

## Statistics

- Every number carries a 95% CI and a W&B run ID. **[locked]**
- **[proposed, phase 3]** Paired comparison on the same questions, with SEs clustered by filing. Use k≥3 samples per question for the stochastic models. Apply Holm correction across multiple comparisons.

## Report charts [locked, see D6]

1. Accuracy vs $/1K tasks (test set, final).
2. Accuracy vs training compute (checkpoints, **dev**).
3. Accuracy vs training-data size (subset runs, **dev**).

## Logged per question, per model [locked, see D3]

Question ID, filing ID, model output, tool calls, cited cells, correctness, tokens (in, cached, out, reasoning) and latency. Saved under `results/`.
