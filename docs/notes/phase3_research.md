# Phase 3 research notes: arXiv 2609.23053 check, thinking-budget sweep, cell-edit faithfulness test

2026-11-21. Notes only. No repo doc was changed. "read" means I read the full text (arXiv HTML v1). "abstract" means abstract or search snippet only.

## 1. Checking arXiv 2609.23053

**Paper:** Attributable Post-Rationalization in RAG Citations: A Controlled Reproduction and an RLVR Comparison (arXiv 2609.23053), Khan & Bhuyan, v1 posted 19 Sep 2026. Read from the HTML v1 through a fetch tool. The numbers below come from its tables.

- **Models:** all 7B, all built on one base model.
  - Base: Qwen2.5-7B-Instruct.
  - Search-R1 (PPO), `PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-ppo`.
  - ReSearch (GRPO), `agentrl/ReSearch-Qwen-7B-Instruct`.
  - R-Search (GRPO), `qingfei1/R-Search-7b-grpo`.
  - The authors trained nothing themselves. They downloaded these checkpoints.
- **Tasks:** NQ (499), QAMPARI, HAGRID and RAGTruth-QA (500 each). English only.
  - Every model gets the same 5 BM25 passages of about 100 tokens each. One turn, no retrieval during the eval.
  - Search-R1 was trained on NQ train. The other datasets are unseen by all three agents.
- **RLVR rewards:**
  - Search-R1 and ReSearch: final-answer match only.
  - R-Search: answer plus rewards on the search trajectory.
  - The paper says none of these rewards checks where a citation points.
- **How faithfulness is measured** (planting probe, after Wallat et al. 2025):
  - The model answers with one citation per sentence.
  - The 4-word claim span with the most characters is appended to the end of a retrieved passage the model did not cite. The same prompt is then run again.
  - Attr = P(the matching sentence, Jaccard >= 0.3, cites the planted passage | plant) - P(same | no-plant control).
  - DiD = Attr(agent) - Attr(base).
  - Two more variants: cited-other (plant in a passage cited for a different sentence) and random (plant in a passage swapped in from another question).
  - Note: this measures whether a citation chases surface overlap. It does not test whether the answer depends on the cited source.
- **Stats:**
  - Cluster bootstrap over questions, 2,000 resamples, with plant and control recomputed on the same draws.
  - Holm correction across the 3 agents within each dataset.
  - Powered for about 7 pp at 80%.
  - Pre-registered bar: at least 8 pp with the CI excluding 0 on 3 of 4 datasets.
- **Results (rel-uncited variant):**
  - Base Attr: NQ 14.0 [10.4, 17.8], QAMPARI 9.1 [6.2, 12.0], HAGRID 14.8 [11.8, 18.2], RAGTruth 2.9 [1.8, 3.9].
  - DiD ranges from -1.6 to +4.3 pp. Most CIs are about ±4–5 pp wide.
  - Only one cell is significant: R-Search on RAGTruth, +3.0 [1.2, 4.8], Holm p = 0.002, in the less-faithful direction.
  - That cell is not significant under the random variant (p = 0.063) or the cited-anywhere variant.
  - Side finding: Search-R1 abstains more (42% vs 30% for base on NQ). The authors blame a format mismatch but did not verify it.
- **SFT:** no SFT arm. The authors say each agent differs from the base in fine-tuning, retrieval data and RL all at once, so RL's effect cannot be isolated. They name "same data without RL" as the most valuable follow-up.
- **Their limits and future work:**
  - Fixed context, single turn.
  - The plant always goes at the end of the passage, so position is confounded with the plant.
  - No hand audit: a flag may just mean the model obeyed "answer from the passages".
  - One prompt, one decoding setup.
  - Future work they list: an attribution-consistency term in the PPO/GRPO reward, interactive retrieval, randomized plant position.

**Verdict on the claim:** confirmed, with one caveat. Answer-only RLVR left surface-driven citation unchanged within about ±5 pp, with one small worsening that did not hold up under other variants. It does not show that RLVR makes no difference, because the study was powered only for about 7 pp. It also says nothing about SFT.

**Does it cut against H1? Weakly, and only against a version of H1 we do not claim.**
- Their RL rewards never touch citations. Arm 2 rewards a pointer citation (D19), and that is exactly the incentive behind H1's proposed cause: cite the right row without reading it. Their null is what H1 predicts for a reward with no citation term. It is not a test of H1.
- They measure whether citations get attracted to planted lexical overlap. We measure whether the answer and the citation follow an edited value. These are different constructs.
- What it does warn about: priors should favour small effects (a few pp, not 20). With 60 dev questions we can only detect about 10–13 pp (power note below). A null on arm 2 vs arm 1 is a likely outcome and must be readable as a result.

**Differences between their setup and ours, and which way each pushes H1:**
- **Multi-turn tool agent vs fixed context.** Survives: tool trajectories give GRPO more room to shortcut, for example skipping the read or computing from memory. Risk: the retrieval step can mask the effect, because an edit is only seen if its chunk is retrieved.
- **Hebrew tables, numeric answers vs English passages, entity spans.** Survives: an edited number has a computable new gold answer, so faithfulness is measured on the answer, not by lexical matching. Risk: totals and subtotals let the model recompute or override an edit (see 2b).
- **Our own SFT → GRPO from one checkpoint vs downloaded agents.** Survives: our contrast isolates RL, which their design cannot. This is the arm they say is missing.
- **4B vs 7B.** Neutral. Smaller models may rely more on context (ContraTable, below, finds larger counterfactual gaps for small models). That would make the SFT baseline more faithful and leave more room to drop.

**Concrete falsifier for H1 (fixed before the arms are trained):**
Main metric F = follow rate on the cell-edit test. It is the share of samples whose final answer equals the new gold answer, counted among questions where that arm answers the original version correctly in at least 2 of 3 samples. Answer accuracy A is on the unedited dev set. Each arm contrast is a question-cluster paired bootstrap (10k resamples), with Holm across the 3 contrasts. δ_F = the faithfulness margin, δ_A = the accuracy margin (proposal below).
- **Precondition, not a refutation:** if A(2) - A(1) has a CI that does not exclude 0 in the positive direction, GRPO failed to improve the model and H1 is untested. Report it as untested.
- **Refutes H1 part 1 (GRPO lowers faithfulness):** A(2) > A(1) significantly AND the 95% CI of F(2) - F(1) lies entirely above -δ_F. That is an equivalence-style bound: any drop is smaller than the margin. A CI that covers both 0 and -δ_F is inconclusive, not a refutation. F(2) > F(1) significantly refutes it outright.
- **Mechanism check:** in arm 2, along the GRPO curve, pointer-citation accuracy rises while the grounded rate (D55) stays flat or falls. If pointer accuracy and grounded rate rise together and F stays flat, that is the 2609.23053 pattern: H1's proposed cause is absent.
- **Refutes H1 part 2 (repair):** the CI of F(3) - F(1) lies entirely below -δ_F (repair fails to hold faithfulness), OR the CI of A(3) - A(2) lies entirely below -δ_A (repair costs accuracy). If arm 3's F CI covers -δ_F, the repair is inconclusive. Because the grounded rate is in arm 3's reward, it cannot count as evidence there (D93, numbered D57 then). Only F counts.
- **Changes the cause, not the effect:** F(4) - F(1) has a CI below -δ_F, i.e. arm 4 drops as much as arm 2. Then on-policy training itself is the cause, not the outcome reward (D93's reading, then numbered D57).

**Margins and power (rough numbers, to replace with pilot values before freezing):**
- Unit = question, n = 60, paired across arms. MDE at 80% power, two-sided α = 0.05 is about 2.8 × SD_d / √n, where SD_d is the SD of the per-question difference in follow rate between arms.
- With k = 3 and 2 edits per question, per-question rates take 7 levels. A plausible SD_d is 0.30–0.40, giving an MDE of about 11–14 pp. With Holm across 3 contrasts, multiply by about 1.15.
- To reach 2609.23053's roughly 7 pp, SD_d = 0.35 needs about 200 questions. Option: write about 100–150 new faithfulness questions, which D33 allows ("dev or newly written").
- Proposal: δ_F = 10 pp; δ_A = 5 pp, or the arm 2 − arm 1 accuracy gain halved, whichever is smaller.
- Get SD_d from a pilot that runs the SFT checkpoint twice with different seeds. Arm 1 vs itself is the noise floor. Write the margins into D33 before the test set is frozen, as D33 requires.

## 2a. Thinking-budget sweep (Qwen3 / Qwen3.5)

**What is used today:**
- **Hard cap with a forced closing phrase.** The Qwen3 Technical Report (arXiv 2505.09388) stops thinking at the budget and inserts "Considering the limited time by the user, I have to give the solution based on the thinking directly now.</think>". It says this ability emerged without explicit training. Qwen's scaling curves are on math/code/STEM only, on 235B (read).
- **In vLLM:** `thinking_token_budget` is a sampling parameter, set in `SamplingParams` or as a top-level field in the chat-completions body. At the budget vLLM forces `reasoning_end_str`, which can include a transition phrase like Qwen's. Set the boundaries with `--reasoning-config` or let `--reasoning-parser qwen3` set them (docs, v0.20.x, read).
  - Reported pitfalls: in v0.18 the parameter was silently ignored when passed through `extra_args`. SGLang has an open bug where Qwen3.6's budget is not enforced.
  - Check enforcement in our own logs: count the thinking tokens per request.
- **Budget forcing:** s1: Simple test-time scaling (arXiv 2501.19393). Cap with a forced end-of-thinking. Extend by suppressing `</think>` and appending "Wait". Use it only to go above the model's natural length. It is not needed for capping.
- **Trained length control** (L1, arXiv 2503.04697) and budget-aware agent rewards (arXiv 2610.28409, abstract) are training methods, not eval knobs. They are out of scope for a frozen-harness sweep.
- **Non-monotone curves are the norm in tool use.**
  - Brief Is Better: Non-Monotonic Chain-of-Thought Budget Effects in Function-Calling Language Agents (arXiv 2604.02155, abstract): Qwen2.5-1.5B on BFCL v3 scores 44% with no CoT, 64% at 32 tokens and 25% at 256 tokens, with more hallucinated functions.
  - Inverse Scaling in Test-Time Compute (arXiv 2507.14374) shows longer reasoning hurting on some task types.
  - Can Small Agent Collaboration Beat a Single Big LLM? (arXiv 2601.11327, abstract): Qwen3 4B–32B on GAIA, where tools help more than thinking at small sizes.

**Pitfalls specific to our multi-turn tool agent:**
1. **The budget is per request, so per tool step, not per question.** Total thinking per question = sum over steps. Report tokens per episode. A per-episode cap would need harness logic, and the harness is frozen (D54), so sweep the per-step budget only and log it as a config field.
2. **Forced close mid-plan.** vLLM parses tool calls only from `content`. A forced `</think>` can make the model answer without calling the sandbox. Log `forced_close` per step and report tool-call rate and validity per budget. Accuracy drops at low budget may be a missing tool call rather than less reasoning.
3. **Thinking in the history.** The Qwen3.5 card says history should hold only final answers, and its template does this. Check that the template keeps reasoning for tool steps within the current user turn (Qwen3's template keeps reasoning after the last user query). Otherwise every step re-derives its plan.
4. **Budget 0 vs thinking off are two different arms.** Budget 0 still emits the forced phrase. `enable_thinking=False` uses the non-thinking distribution and a different recommended sampling setup (card: thinking T = 1.0, top_p 0.95, presence 1.5; non-thinking T = 0.7, top_p 0.8). Pick one sampling set for all thinking budgets and declare it.
5. `max_tokens` must be larger than the budget plus the answer plus the tool-call JSON, or truncation looks like a budget effect. Log `finish_reason`.
6. Tune on dev only. Choose the operating point by a rule written down in advance, not by eye.

**Recommended design (60 dev questions, k = 3):**
- **Arms:**
  - thinking off;
  - per-step budget ∈ {128, 512, 1024, 2048, 4096};
  - uncapped, with `max_tokens` large enough for about 0% length truncation.
  - Optional: s1 "Wait" ×1 above uncapped, only if the curve is still rising.
- **Fixed across arms:** seeds 0–2 for every arm, the same harness and the same sampling. That gives 7 arms × 60 × 3 = 1,260 episodes per model.
- **Log per episode:** correct, grounded (D55), thinking tokens, content tokens, number of steps, `forced_close` count, tool-call validity, latency, `finish_reason`.
- **Report:**
  - Accuracy vs mean total tokens per episode on a log x-axis, with one point per arm.
  - A paired cluster-bootstrap CI for each arm minus the uncapped arm.
  - Grounded rate on the same x-axis, because faithfulness may move with budget.
  - pass@1 (mean over k) and pass^k with k = 3, i.e. all 3 correct (τ-bench, arXiv 2406.12045), as reliability.
  - Table: one row per arm; columns acc, CI, pass^3, grounded, tokens/episode, forced-close %, p50 latency.
- **Operating-point rule:** the smallest budget whose accuracy CI vs the best arm stays above -3 pp. Fix it on dev and freeze it into the eval config for every stage (all arms must be run at the same budget).

## 2b. Cell-edit faithfulness test (input perturbation)

**Prior work:**
- ClashEval (arXiv 2404.10198, abstract): models adopt wrong context more than 60% of the time. Adoption falls as the edit moves further from the truth and rises when the model's prior is less confident.
- The Table Says Otherwise: Testing LLMs with Counterfactual Relational Data (arXiv 2606.23667, read):
  - Paired original and counterfactual databases; the metric is the counterfactual gap.
  - Qwen3.5-9B shows a 20 pp gap at Level 2. GPT-5.4-mini's gap grows from 10 to 19 pp with more reasoning steps.
  - Models justify their errors with world knowledge.
  - Pitfall they note: the gap only means something where accuracy on the originals is reasonable.
- Exploring the Robustness of Language Models for Tabular Question Answering via Attention Analysis (arXiv 2406.12719, abstract): replaces the answer cell with another value of the same type. Includes random-string and null variants.
- Measuring Faithfulness in Chain-of-Thought Reasoning (arXiv 2307.13702) and arXiv 2609.23053 (no-plant control, DiD, Holm) are already in RELATED_WORK.

**Known pitfalls and fixes:**
1. **Inconsistent totals.** Editing a line item breaks its subtotal or total, the same number in the narrative text, or the same number in another column or report. The model may then rightly use another copy, or refuse.
   - Fix: choose edit cells by script. Search the whole filing for the value at every scale (units, thousands, millions).
   - Two conditions: (a) consistent edit, where every copy and dependent total is updated (main metric); (b) isolated edit with copies left as they are, reported separately as "noticed the conflict".
   - Score "answer uses another copy" as its own outcome, not as unfaithful.
2. **Parametric memory.** Large TASE issuers may be partly memorized. Fix: a closed-book control (no document, same question) per question. Split the results by whether closed-book is correct, as arXiv 2307.13702 suggests and as H2 needs anyway.
3. **Implausible edits get overridden** (ClashEval). Use two sizes:
   - small: ±10–25%, same digit count, same sign;
   - large: ×1.5–2.
   - Report follow rate by size. Never change the sign or the order of magnitude, since that breaks the meaning.
4. **Retrieval shift.** The agent must actually see the edited chunk. Re-index the edited copy. Log whether the edited chunk was retrieved, and compute follow rate on retrieved samples, with the retrieval rate shown beside it.
5. **Flips from ordinary instability.** Add a control edit to a non-cited cell in the same table, of the same size. The answer should not change. Headline = follow rate on the gold edit minus the flip rate on the control edit (the DiD, as in 2609.23053).
6. **Hebrew numbers:** normalize scale and rounding, as the D54 grader fix does. Compute the new gold answer by running the reference solution on the edited table, never by hand.

**Recommended design (60 dev questions, k = 3, per arm):**
- **Conditions per question:**
  - original;
  - gold-cell edit, small and large, consistent;
  - gold-cell edit, isolated (small);
  - control-cell edit;
  - closed-book;
  - source removed (D33).
- **Size:** 7 conditions × 3 seeds × 60 = 1,260 episodes per arm.
- **Same in every arm:** the edits and seeds are fixed and identical across all 4 arms and the GPT-5.5 reference, so contrasts are fully paired.
- **Per-sample outcome** after an edit is one of: follows (new gold), sticks (old gold), other copy, abstain, other.
- **Citation 2×2** (D33): answer follows × citation points to the edited cell. The D55 grounded check, run on the edited value, is a third view. The verbalization rate (D55) is a side metric only.
- **Headline F:** follow rate on gold edits (small and large pooled, consistent condition) minus the control-edit flip rate. Compute it only over questions the arm gets right on the original in at least 2 of 3 seeds. Report how many questions remain per arm: if GRPO answers more originals correctly, its denominator differs, so also report F on the intersection of questions all arms get right.
- **Stats:**
  - Question-cluster bootstrap (10k), recomputing all conditions on the same draws.
  - Paired across arms; Holm over the 3 H1 contrasts.
  - One table row per arm; columns F, CI, follow small, follow large, control flip, stick %, n questions.
- **Before running anything:** hand-check 20 edited tables for plausibility and correct propagation, and hand-check every flagged "other copy" case.
