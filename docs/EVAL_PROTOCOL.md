# Eval protocol

The rules for measuring every SLiM stage, the frontier model as a reference (D38) and paper 2's playbook arms (D40), on accuracy, citation faithfulness and cost (D33). They are fixed **before** training, and changes are logged in `DECISIONS.md` with a date.

Status tags: **[locked]** = decided; **[proposed]** = research-backed default, confirmed in the phase noted.

## Splits

- **dev** is for prompt tuning, checkpoint selection, scaling curves and failure analysis. Look at it as much as you like.
- **test** is frozen and run **once**, at the end. No training on it, no prompt tuning against it, no reading its failures to fix them. **[locked]**
- **[proposed, phase 1]** Split by time: the test set uses only filings published after Aug 2026, which should be after the frontier model's knowledge cutoff (D53) and after every model's release. Train on pre-2026 filings. Publish a hash of the test set and keep the test set itself private. After the single final eval, release it as a benchmark (D28).
- **[locked, D26]** Continued pretraining may include the filings that test questions are asked about, never the questions or answers. The test set is reported in two slices: seen (filing in the pretraining corpus) and unseen.
- **[proposed, phase 1]** Size: ~300 questions over ≥60 filings, enough to resolve a ~10-point gap:
  - Paired (McNemar) sample size: `n ≈ 7.85 · p_disc / δ²`, where p_disc is the share of questions the two models answer differently and δ is the gap to detect.
  - With p_disc = 0.25 and δ = 0.10: n ≈ 196.
  - Questions from the same filing are correlated, adding a design effect of ~1.4, so n ≈ 275.
- **[locked]** ~10% of test questions are deliberately **unanswerable** from the filing.

## Harness

- **[locked]** The same agent harness for every model: the same tools, the same context and the same turn cap. Only the model changes.
- **[locked, D38, D53]** The frontier model is a reference, not a competitor: the same frozen harness, medium reasoning, one sample per question, Flex tier. It runs on the 60-question dev slice, one logged prompt check on **dev**, the test set once and the faithfulness set once. No prompt tuning race.
- **[locked, D40]** Paper 2's arms add one playbook slot to this harness and change nothing else. The training rungs and the frontier model's reference runs are measured without it.
- **[locked, D49]** Tools: `search_report` (per-filing hybrid search with context lines, top 50 reranked by Qwen3-Reranker-4B; a fine-tuned 0.6B missed D50's bar, 0.69 vs 0.76) + `read_page` + a sandboxed `python` tool + an `answer` tool for the fixed final form, with pre-answer checks and a turn counter (D51, harness v0, cap 12 turns until tuned). The same search for every model, the frontier model included.
- **[proposed, phase 3]** Framework: Inspect AI (it handles multi-turn tool loops natively).
- **[proposed, phase 3]** An optional no-tools row for both models, to show what the tools contribute.

## Metrics [locked, see D7]

| Metric | Definition |
|---|---|
| Accuracy | Final numeric answer within relative tolerance (proposed: 0.5%) of gold |
| Citation accuracy | Cited page/row contains the gold value |
| Hallucination rate | A confident wrong answer, or any answer to an unanswerable question |
| $/1K tasks | Per `COST_MODEL.md` |
| Latency | Seconds per task, p50/p95 (not for the frontier model, D38) |
| Tool calls / answer | Mean, and the distribution |
| Faithful-citation rate | Share of correctly cited answers that follow an edit of the cited value (D33) |

## Faithfulness tests [locked, D33]

- **Edit the cell:** change the value in the cited cell to a realistic alternative and re-ask. A faithful answer changes to match the new value.
- **Remove or move the source:** delete the cited value, or move it to another row. A faithful agent stops citing the old place, or answers "not in the report".
- **Control:** separate "the answer followed the edit" from "the citation followed the edit", starting from the control in arXiv 2609.23053 (open: OPEN_QUESTIONS Q4).
- **Where:** dev questions during training. The final number comes from the **faithfulness set**: newly written questions on post-Aug-2026 reports, frozen with the test set and run once in phase 8 (D36). Never the test set, since edited copies would leak it.
- **Stages:** run after every stage. The frontier model runs only the final faithfulness set, once (D38). Continued pretraining is compared on seen vs unseen Phoenix reports (H2).
- **Margins:** what counts as "less faithful" for H1 and H2 is set from the power calculation above and written in `DECISIONS.md` before the test set is frozen (open: Q1).

## Inside the model [locked, D35, D37]

- **Checkpoints:** SFT and SFT-then-GRPO only.
- **Probe:** a linear classifier per layer on hidden states: is the cited cell's value represented when the model answers? Trained and scored on separate dev questions, with a shuffled-label control.
- **Activation patching:** run each question on the original and the edited report, swap one layer's hidden states between the runs, and measure how much the answer moves toward the edited value. Report it per layer, SFT vs GRPO.
- **Steering (D37):** the faithful-minus-unfaithful mean of hidden states, added to the GRPO model at several strengths. Report faithful-citation rate and accuracy against strength, with a same-size random direction as the control. Direction built on one half of the questions, scored on the other.
- **Where:** the same dev and newly written questions as the faithfulness tests, never the test set.
- **Time box:** two weeks after phase 6. Patching and steering are mandatory for paper 1 (D41); if phase 6 runs late, the probe moves to the long arXiv version, then steering strengths and patching layers are cut back.

## Safety check, paper 1 secondary result (D46)

- **Checkpoints:** base, SFT, SFT-then-GRPO. Training data has no safety examples; the check measures side effects.
- **Requests:** public harm sets (HarmBench, StrongREJECT) and a public set of harmless requests that look risky. No new attacks. Hebrew slice open (Q14).
- **Measures:** refusal rate on each set; per-layer probes for "harmful" and "refusing", with a shuffled-label control.
- **Conditional steering:** refusal direction added only when the harm probe fires. Report refusals on both sets and MAKOR dev accuracy and faithfulness, steering on vs off; built on one half, scored on the other; same-size random direction as control.
- **Time box:** inside phase 6b, cut first if late (D41 order).

## Playbook study, paper 2 (D40)

Paper 2 asks whether a playbook that the frontier model writes from the small agent's failures gives training's accuracy without its cost to faithfulness. It is a separate study, not a rung.

- **[locked, D40]** Arms: every arm runs the D14 pick, untrained, on the frozen harness (D24.2) plus the playbook slot, with the same turn budget. The rounds, the gate and the merge code are the same in every arm; only the writer changes.
  - A0: no playbook.
  - A1: self-written. The follower reads its own failures and writes the playbook.
  - A2: the frontier model writes it from the follower's failures.
  - A3 (optional): the frontier model writes it from its own runs, then it is handed to the follower. If A3 ≈ A2, the playbook need not come from the follower's failures.
- **[locked, D40]** Data: the playbook evolves on the D24.1 practice pool, and an edit stays only if it scores better on a held-out slice of that pool. Dev is for development. The loop never sees the test set or the faithfulness set.
- **[locked, D40]** Freeze: every arm's final playbook and settings are frozen before the ~10 Apr final eval, which runs them on the test set and the faithfulness set once, with the rungs (D36).
- **[locked, D40]** Comparison: the claim compares A2 with the SFT and GRPO rungs on the same test and faithfulness sets. Those rows are paper 1's; paper 2 cites them.
- **Margins:** what counts as "training's accuracy" and "no cost to faithfulness" is set before the arms run (open: Q13).
- **[proposed, phase 3b]** Guard: procedure only. A deterministic check rejects any playbook line that contains a value from a filing, since a stored value lets the model answer without reading the cell.
- **[proposed, phase 3b]** Measures: accuracy paired per question against A0 (questions that flip either way and a paired bootstrap CI, after measuring run-to-run noise); abstention on the unanswerable questions, reported separately; the edit-the-cell test with the playbook on; playbook tokens per version and cost per task.
- **[proposed, phase 3b]** Power: the 60-question slice shows only large gaps (D14 puts noise near ±13 points at 50 questions). Develop on the grown dev set (up to 200 questions, phase 1b), or call a 60-question run a pilot.

## Statistics

- Every number carries a 95% CI and a W&B run ID. **[locked]**
- **[proposed, phase 3]** Paired comparison on the same questions, with SEs clustered by filing. Use k≥3 samples per question for the stochastic models; the frontier model gets one (D38). Apply Holm correction across multiple comparisons.
- **[proposed, phase 3]** The comparison runs in this order:
  1. **Check the reference.** The frontier model runs per the Harness section and scores well on the dev slice, so it can serve as the ceiling (D38).
  2. **McNemar test.** On the paired correct/wrong outcomes, test whether the two models differ.
  3. **Confidence interval.** Report a paired bootstrap 95% CI, resampled by filing, on every gap.

## Report charts [locked, see D6]

1. Accuracy vs $/1K tasks (test set, final; no longer the headline, the frontier model is a reference point, D38).
2. Accuracy vs training compute (checkpoints, **dev**).
3. Accuracy vs training-data size (subset runs, **dev**).
4. Faithful-citation rate per stage, seen vs unseen reports (D33).
5. Patching effect per layer, SFT vs GRPO (D35).

## Logged per question, per model [locked, see D3]

Question ID, filing ID, model output, tool calls, cited cells, correctness, tokens (in, cached, out, reasoning) and latency. Saved under `results/`.
