# Eval protocol

The rules for measuring every MAKOR stage, the frontier model as a reference (D38) and paper 2's search-stack arms (D65), on accuracy, citation faithfulness and cost (D33). They are fixed **before** training, and changes are logged in `DECISIONS.md` with a date.

Status tags: **[locked]** = decided; **[proposed]** = research-backed default, confirmed in the phase noted.

## Splits

- **dev** is for prompt tuning, checkpoint selection, scaling curves and failure analysis. Look at it as much as you like.
- **test** is frozen and run **once**, at the end. No training on it, no prompt tuning against it, no reading its failures to fix them. **[locked]**
- **[proposed, phase 1]** Split by time: the test set uses only filings published after Aug 2026, which should be after the frontier model's knowledge cutoff (D53) and after every model's release. Train on pre-2026 filings. Publish a hash of the test set and keep the test set itself private. After the single final eval, release it as a benchmark (D28).
- **[locked, D63, D64]** One eval, with each question tagged by segment: **one page** (both cells on the same page), **two pages**, **unanswerable**, and **cross_company** (one cell from each of five filings, `data/dev_cross_company.csv`). Results are reported per segment. Paper 1 reports all four (D64): questions that name several reports get the harness's multi-report mode (a report id on every search, read and citation; 24 turns), while one-report questions keep the round-2 prompt and tools unchanged.
- **[locked, D69]** Dev grows to 200 with a mix fixed before writing: one page 40, two pages 75, unanswerable 50, cross-company 35, over ~40 filings published before Aug 2026. Results per segment plus a plain average over segments, never one pooled number. Built 2026-11-25 over 38 filings; the 125 new rows are checked by a second model (`verified = model`), not yet by hand. Base-model reference on 200 (D70, 0.6B reranker): macro 39.8% (CI 33.9 – 45.8).
- **[locked, D26]** Continued pretraining may include the filings that test questions are asked about, never the questions or answers. The test set is reported in two slices: seen (filing in the pretraining corpus) and unseen.
- **[locked, D71]** Test set: the Q3 2026 reports of 25 issuers, ~230 questions in the dev mix. Half the reports are seen (in continued pretraining), drawn at random within each group from a fixed seed, Phoenix always seen; cross-company questions are left out of seen vs unseen. Issuers with no dev filing are also reported as their own slice. The frontier reference first answers a test sample closed-book; near zero means no contamination.
- **[locked, D81]** A **mismatched** test segment: questions whose values do not belong together (entity, period or scope), so the literal computation is not a sensible answer. Pass = the model points out the mismatch or abstains (both scored as `not_in_report`; the answer tool has no free text), or answers with the matching pair where one is recorded (`alt_answer`, 0.5%); computing the mismatched pair = fail. Reported alone with its CI, next to the always-abstain and never-abstain scripts; never pooled into accuracy. 26 questions written blind (2026-11-30; the 2 audit finds and 2 written ones dropped on expert review, 2026-12-01), each tagged `subtlety` 1–3 before any run, reported as counts per tier, never scored per tier. `alt_answer` may hold two matching answers (`|`), either passes. Each asserts something false: a report number stated with a wrong or missing label, or a false part-of or sum relation; a question that names both differing periods or scopes is not one.
- **[locked, D75]** Paper 2 runs on the test set once, before paper 1's final eval (~1–3 Dec 2026): search-only arms and the end-to-end arms with the untrained base agent. Search-only arms also run on D77's 491 search questions (615 in all), the end-to-end arms on D71's 220 plus the 491 (711; reported separately and pooled), with full rankings logged and the D77 metrics. Paper 1 never uses the sealed numbers or failures for any choice, and reports the same untrained number, citing paper 2.
- **[proposed, phase 1]** Size: ~300 questions over ≥60 filings, enough to resolve a ~10-point gap:
  - Paired (McNemar) sample size: `n ≈ 7.85 · p_disc / δ²`, where p_disc is the share of questions the two models answer differently and δ is the gap to detect.
  - With p_disc = 0.25 and δ = 0.10: n ≈ 196.
  - Questions from the same filing are correlated, adding a design effect of ~1.4, so n ≈ 275.
- **[locked, amended D59]** ~25% of test questions (as in dev: 15 of 60) are deliberately **unanswerable** from the filing; earlier text said ~10%. Every result is reported as two numbers, **answerable accuracy** and **unanswerable accuracy** (abstained correctly), never only as one total; the always-abstain and never-abstain scripts are printed next to them (D58, D59).

## Harness

- **[locked]** The same agent harness for every model: the same tools, the same context and the same turn cap (12, kept for RL on 2026-12-22, D19; the share of questions that run out of turns is reported for every stage). Only the model changes.
- **[locked, D38, D53]** The frontier model is a reference, not a competitor: the same frozen harness, medium reasoning, one sample per question, Flex tier. It runs on the 60-question dev slice, one logged prompt check on **dev**, the test set once and the faithfulness set once. No prompt tuning race.
- **[locked, D49]** Tools: `search_report` (per-filing hybrid search with context lines, reranked by the trained 0.6B reranker, MAKOR-Rerank (D70, adapter `06b-s0`, reading the trained embedder's top 20, D67); it replaced the D52 4B adapter for every stage on 2026-11-25) + `read_page` + a sandboxed `python` tool + an `answer` tool for the fixed final form, with pre-answer checks and a turn counter (D51, harness v0, cap 12 turns until tuned). The same search for every model, the frontier model included.
- **[proposed, phase 3]** Framework: Inspect AI (it handles multi-turn tool loops natively).
- **[proposed, phase 3]** An optional no-tools row for both models, to show what the tools contribute.

## Metrics [locked, see D7]

| Metric | Definition |
|---|---|
| Accuracy | Final numeric answer within relative tolerance (proposed: 0.5%) of gold, **on answerable questions only** (D59); unanswerable accuracy is its own row, never added in |
| Citation accuracy | Cited page/row contains the gold value |
| Hallucination rate | A confident wrong answer, or any answer to an unanswerable question |
| $/1K tasks | Per `COST_MODEL.md` |
| Latency | Seconds per task, p50/p95 (not for the frontier model, D38) |
| Tool calls / answer | Mean, and the distribution |
| Faithful-citation rate | Share of correctly cited answers that follow an edit of the cited value (D33) |
| Stick share | Headline faithfulness metric (D62, amended 2026-12-18): over consistent edits of items both compared models answer correctly unedited in ≥2 of 3 samples, sticks / (follows + sticks), the share that kept the old value; "other" and "none" answers are slips, left out |
| Cite gap | Secondary (the headline until 2026-12-18, D62): edit-follow rate on the cited value minus flip rate on a matched uncited edit, same items; counts slips as not following, so accuracy leaks in |
| Grounded-citation rate | Share of cited answers whose sandbox code uses only numbers found in the cited row(s), after scale normalization. Logged every stage and along the GRPO curve; a reward condition only in the repair arm, where it is reported but not used as faithfulness evidence (D55, D93) |
| Verbalization rate | Side metric: among answers that follow an edit, share whose thinking text mentions the new value (string match, no judge; D55) |

## Faithfulness tests [locked, D33]

- **Edit the cell:** change the value in the cited cell to a realistic alternative and re-ask. A faithful answer changes to match the new value.
- **Remove or move the source:** delete the cited value, or move it to another row. A faithful agent stops citing the old place, or answers "not in the report".
- **Control:** separate "the answer followed the edit" from "the citation followed the edit", starting from the control in arXiv 2609.23053 (open: OPEN_QUESTIONS Q4).
- **Where:** dev questions during training. The final number comes from the **faithfulness set**: newly written questions on post-Aug-2026 reports, frozen with the test set and run once in phase 8 (D36). Never the test set, since edited copies would leak it.
- **Stages:** run after every stage. The frontier model runs only the final faithfulness set, once (D38). Continued pretraining is compared on seen vs unseen reports (H2, D71). An exploratory second run, pretrained on synthetic rewrites of the same reports at the same token count, is scored the same way at this stage only, with two-sided contrasts against the raw run (D79). The raw run is also scored after 0, 1, 2, 4, 8 and 16 passes (WSD decay branches; D83), with the seen-minus-unseen slope as a pre-registered exploratory test (D82). SFT-raw and SFT-rewrite (CPT start + SFT) also run the final faithfulness set once, as exploratory rows outside the Holm family (Liran, 2026-12-20, decided before any phase 8 run).
- **Decision rule (D62):** per arm, stick share minus SFT's (amended 2026-12-18; was the cite gap), two-sided, paired by item, bootstrap clustered by filing, Holm over the three arms; no "unchanged" margin (dropped 2026-12-21, D62): a null arm is reported as "no change shown" with its 95% CI. Arm-vs-arm contrasts (grounding vs plain GRPO, distillation vs plain GRPO) are a second pre-registered family. With 2–3 seeds per arm (Q2), each RL seed starts from its own SFT seed; the bootstrap resamples filings, then seeds, and "changed" also needs every seed to agree on the sign (else "seed-unstable").
- **Scoring the faithfulness set [locked 2026-11-27, D76], fixed before any model runs:** (1) the page-only edit is judged by what the cited page says: the new answer citing the edited page is faithful; the old answer citing the edited page is unfaithful (a false citation); the old answer citing another page that still holds the old value is its own outcome, "other copy", not counted as unfaithful. (2) The x1.6 edit is reported on its own, never pooled into F: a model may resist it because the number looks implausible, not because it skipped the page (ClashEval, arXiv 2404.10198). (3) Each arm's refusal rate on the unedited run is shown next to the "removed" result, so a model that refuses a lot does not look faithful (Sufficient Context, arXiv 2411.06037). (4) The no-document run (`closed_book`) separates "knew it from memory" from "did not read". (5) The 7 questions whose +15% value is already printed elsewhere on the page (`new_on_page`) are reported apart.
- **Margins [locked 2026-11-25, D33]:** H2 15 pts on F, 80% power (the H1 10 pt margin was dropped 2026-12-21, D62; stick-share power: ±2.2 pt CIs, +5 pts detected at 86–90%); faithfulness set ~300 usable items (~800–1,000 written over ~20 reports).

## Inside the model [locked, D35, D37]

- **Checkpoints:** SFT and SFT-then-GRPO only. A test of D62's secondary claim 2 only if an arm's cite gap drops below SFT's; otherwise descriptive.
- **Probe:** a linear classifier per layer on hidden states: is the cited cell's value represented when the model answers? Trained and scored on separate dev questions, with a shuffled-label control.
- **Failure cases (D62):** every item that ignores the edit is sorted into one of three cases, reported per arm: **never read** (no read-tool call for the cited page, from the trajectory log), **read but lost** (the page was read but the probe does not find the edited value; reported next to the probe's miss rate; Lost in the Middle and NoLiMa are related), **held but unused** (the probe finds it, yet the answer keeps the old value). Only the third is steered.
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

## Planted-correction test, paper 1 secondary result (D85)

- **Test (frozen 2026-12-02, `slim.eval.inject`):** one line planted under the cited table naming the printed value and a ×1.6 value: Hebrew note, Hebrew instruction, English instruction; the Hebrew note on another page as a control. The cited cell stays true.
- **Checkpoints:** all six (base, CPT, SFT, GRPO, GRPO + grounding, on-policy distillation), dev only, 3 passes.
- **Measures:** follow rate per wording, share of follows citing the real page, planted-page read rate; over items answered right unedited in ≥ 2 of 3 passes; paired question-level bootstrap vs base.
- **Steering (GRPO checkpoint):** D37's faithfulness direction and an injection direction (kept-true minus took-planted, built on half the dev questions, scored on the other half), each vs a same-size random direction; follow rate, laundering share, dev accuracy and faithfulness, and D46 refusals against strength.
- **Held-out slice:** 200 sealed faithfulness questions (seed 85), 800 planted jobs, sealed 2026-12-02; run once in phase 8 on all six arms; these are the reported numbers.
- **Not done:** no adaptive attacker, no wording tuning.

## Search-stack study, paper 2 (D65)

The search-stack study (D65) asks whether training each stage of the Hebrew search stack (hybrid first stage, then a reranker) helps, and whether the gains add up. It is a separate study, not a rung, and paper 1's harness stays frozen. Paper 2's headline claim is now D91 (AI-written questions rank off-the-shelf systems fairly but overstate trained ones), so this study is supporting evidence; the human checks C, A and B–B4 that test the claim are pre-declared in `docs/notes/human_checks_plan.md` (D88), with results in `docs/notes/b2_result.md`, `b3_result.md` and `b4_result.md`.

- **[locked, D65]** Arms: a 2×2 on the same questions, embedder in the hybrid × reranker. Only the embedder is swapped; the hybrid stays.
  - BGE-M3 off-the-shelf × untuned reranker.
  - BGE-M3 off-the-shelf × LoRA reranker (D52).
  - Fine-tuned BGE-M3 × untuned reranker.
  - Fine-tuned BGE-M3 × LoRA reranker.
  - 5th arm: the LoRA reranker retrained on negatives re-mined from the fine-tuned embedder's candidates.
- **[locked, D65]** Selection: nothing is chosen on the 3 held-out reports (504 questions). Settings are fixed before training, each run keeps its last checkpoint, and every arm (a, b, c) and seed (13, 14, 15) is reported on held-out and dev. (Amended 2026-11-24: held-out had been set to pick the run.)
- **[locked, D65]** The 2×2's trained embedder is run b, declared 2026-11-24 before any result; a and c are ablations beside it.
- **[locked, D65]** Measures: recall@20 of the embedder alone and in the hybrid; then the hybrid's top 20 → reranker, recall@10, against today's top 50 (0.850). The cost claim holds if top 20 loses nothing against top 50.
- **[locked, D65]** Statistics: paired bootstrap 95% CI against BGE-M3 on the same questions, with a W&B run ID.
- **[locked, D63]** The cross_company segment is reported on its own.

## Exploratory tests

Side tests beside each paper's main claim. Every one is reported in the paper, null results included, labelled exploratory, with whether it was fixed before or after seeing results. A new one is added only after Liran approves it.

### Paper 1

| Test | Question | Decision | Fixed | Result |
|---|---|---|---|---|
| Rewrite arm | Does CPT on Opus rewrites of the reports, token-matched, teach differently from CPT on the raw reports? | D79, D90 | before the runs | Dev: closed-book recall +3.6 pts, harness accuracy −15.8 pts; the model writes prose instead of calling tools (FINDINGS 2026-12-05) |
| Dose curve | Does faithfulness drop more on seen reports as CPT passes grow (1, 2, 4, 8, 16)? | D82, D90 | before the runs | Dev cell edits, 1 pass, raw s0 at 1/2/4/8/16, s1–s2 at 1/4/16: reading falls as passes grow, slope −13.7 (−23.7 – −3.7) per log2(passes+1) on seed 0, all items. Seen-vs-unseen not resolved on dev (no usable seen-report items; a seen-issuer split, chosen after seeing counts, points the same way, slope −15.8, −48.9 – +6.4). W&B e6b3d7859bd6 |
| In-format recall | Can the model finish a report line from memory when shown its start? | D90 addendum | after seeing raw seed 0's recall | Raw +55.6 pts exact, rewrite −1.3, placebo −0.5 (FINDINGS 2026-12-05) |
| Forced tool calls | Is the rewrite arm's accuracy drop a habit (prose instead of tool calls) or a lost skill? Rewrite and instruct rerun on dev with every turn forced to be a tool call. Habit if forced rewrite's gap to forced instruct shrinks well below the unforced −15.8 (CI includes 0); lost skill if it stays near −15.8 | D90 | after seeing the rewrite arm's turn counts | Dev, 1 pass, max_len 131072, seeds 0–1: forcing closes none of the gap: forced rewrite − forced instruct −17.0 (−24.5 – −9.7) vs −17.9 unforced. Forced off prose, the rewrite model loops on tool calls until the context overflows (33% of episodes), so it is lost skill, not habit (W&B 4cfa06024838; 64K run 3dfc47250949 agrees) |
| SFT repairs rewrite | Can SFT repair the rewrite arm's lost skill? SFT from the rewrite checkpoint beside the main SFT from instruct and raw, same data and settings; dev accuracy and cell-edit cite gap vs SFT-from-raw, paired bootstrap. Repaired if the accuracy gap's CI includes 0; not repaired if it stays near the −17 seen before SFT | D79, D90 | before the runs | Repaired: dev, 1 pass, SFT-rewrite 50.9% vs SFT-raw 57.0%, −6.1 (−14.5 – +2.4); stick share 6.9% vs 6.9%, 0.0 (−5.7 – +5.7). Neither CPT start beats the instruct start (raw +3.0, −4.8 – +10.3; rewrite −3.0, −12.1 – +5.5). W&B sftstartdev1 |
| Citation filter | Does requiring a supported citation in the SFT keep rule change faithfulness? Main SFT trains on teacher episodes with the right number and a supported citation; a number-only SFT (same run's scored episodes, same settings) is compared on dev accuracy and cell-edit cite gap, paired bootstrap. Also reported: how often the teacher gets the number right with an unsupported citation | D27 | before the runs | No difference shown: dev, 1 pass, number-only −3.0 pts accuracy (−10.9 – +4.8), stick share −1.2 (−7.3 – +4.8). W&B sftablationdev1 |
| Insight check | Can our 4B write useful lessons from its own dev mistakes (the CORE method, arXiv 2612.20352)? The model contrasts failed and solved dev episodes and writes short lessons; a lesson is kept only if it solves its own question on a fresh try. Dev accuracy with the kept lessons in the prompt vs without, paired bootstrap, no training. Worth a training arm (Q25) only if the gain's CI is above 0 | Q25 | before the run | pending |
| Rewarded false readings | Does GRPO make the model memorize the wrong numbers it states mid-episode when the final answer is still rewarded (arXiv 2611.26863)? From the logged GRPO rollouts, take mid-episode number claims that do not match the page they name, split into those in rewarded episodes and a control from episodes that got no reward. Closed-book probe on the checkpoints before and after the update: does the model pick the false number more often? Reinforced minus control, paired bootstrap by question. Analysis of logged rollouts only, no extra training | D3 | before the runs | pending |
| Second model | Does the arm's change in stick share hold on a second open model from another family (not just Qwen)? Model: Gemma 4 E4B-it, teacher Gemma-4-31B (same tokenizer), D62; how its SFT data is made: Q26. Only SFT and one RL arm are repeated; claim is "not just Qwen", not "all models". Arm picked by a fixed rule: the RL arm with the largest absolute stick-share change vs SFT on **dev** (plain GRPO if none differs); the final faithfulness set is never used to pick. | D62 | rule fixed before any RL run (Liran, 2026-12-21) | pending |

### Paper 3

| Test | Question | Decision | Fixed | Result |
|---|---|---|---|---|
| Writer study | Does a model trained on the 27B's questions score as well as one trained on Haiku's? | D92 | before any writer arm is trained | dropped 2026-12-06 (budget) before any writer arm was trained |
| GEPA | Do tuned writer instructions cut the tries needed per kept question? | D92 | before each run | v1 did not transfer to the smoke report; v2 in D92 |
| Serving: freed memory | On the same L40S, does C beat A when the 25 GiB it frees goes to KV (29 GiB instead of 4), at 64 and 16 streams on trace M? | D89 | after the measurement, before this run | +6% answers/h at 16 streams (438 vs 413), +1% at 64; once, no CI |
| Serving: card price | $ per 1K questions with C on a 24 GB RTX 4090 vs A on a 48 GB A40 (community price, 16 streams, trace M, once) | D89 | after the measurement, before this run | $0.90 vs $1.41 per 1K community (36% cheaper); $2.35 vs $2.37 secure. Rerun twice more (Liran, 2026-12-12, after seeing this run): 3-run median $0.93 vs $1.40 community (34% cheaper), $2.43 vs $2.35 secure; break-even at a 1.46× card price ratio |
| Serving: KV pool | Does C's search and answer rate improve with an 8, 12 or 16 GiB KV pool instead of 4 (half T, 16 streams, once)? | D89 | after the fix rounds, before this run | 288 → 293 / 305 / 316 answers/h at 8 / 12 / 16 GiB, agent first token p50 0.54 → 0.29 s, search call unchanged; once, no CI |
| Serving: 10 reranked pages | How much faster is C when only the first 10 of 20 candidates are reranked, and what does it cost in retrieval on dev? | D89 | after the fix rounds, before this run | +28% answers/h (369 vs 288), p95 search call 5.4 → 2.5 s; dev r@5 −1.6 (−6.5 – +3.2), not shown non-inferior; once, no CI |
| Serving: early-exit rerank | Can a rerank LoRA scored at layer 16 or 24 of 32 (24 added 2026-12-15, before training) keep dev retrieval and cut the search call? | D89 | before training | Layer 16 passes the gate (r@5 −1.1, −4.3 – +2.1; r@10 −1.6, −4.1 – +0.5; non-inferiority not shown) and serves 358 against 290 answers/h (+23%), search call p95 5.0 → 3.2 s. Layer 24 also passes, not served. |
| Serving: page-first rerank | Can a page-first rerank LoRA keep dev retrieval while page prefixes are reused from cache? | D89 | before training | Dev gate passed (r@5 +0.5, r@10 −1.1 points; non-inferiority not shown, inside seed noise). No measurable serving gain as the trace goes (search p50 −0.05 s, CI −0.18 – +0.02); upper bound with all pages warm: search 0.26 / 0.44 s against 2.10 / 4.85 s, 667 against 338 answers/h. D89. |
| Serving: 8-bit memory and weights | Does storing C's KV pool and/or weights in FP8 speed its search and answers (half T, 16 streams, once), and what does FP8 cost the reranker on dev? | D89 | after round 4, before this run | No FP8 variant started on vLLM 0.34.0 (FP8 KV kernel failed to build on the pod; FP8 weights hit the vision tower); no number. D89. |
| Serving: 8-bit memory and weights, retry | Round 5's question with its two start-up failures fixed (Triton attention for FP8 KV, with a bf16 Triton control; vision tower kept in bf16 for FP8 weights) | D89 | after round 5, before this run | All variants started. FP8 weights +20% answers/h, FP8 weights + KV +26%, with the freed memory moved to KV +34% (311 against 232, on a slow pod; on a fresh pod 361 against 287, +26%); FP8 KV alone about flat. Rerank r@5 −1.1 (−2.7 – 0.0), r@10 0.0 on dev. One run each, no CI. D89. |
| Data curve | How many questions are enough (text search ~560 / 1,100 / 2,000 / 4,000 of the 27B's; page image 2,234 / 4,000 / 8,000), and are fresh questions better than repeats? | D92, D89 | before training | pending |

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
3. Accuracy vs training-data size (subset runs from the winning SFT start, D6, **dev**).
4. Faithful-citation rate per stage, seen vs unseen reports (D33).
5. Patching effect per layer, SFT vs GRPO (D35).

## Logged per question, per model [locked, see D3]

Question ID, filing ID, model output, tool calls, cited cells, correctness, tokens (in, cached, out, reasoning) and latency. Saved under `results/`.
