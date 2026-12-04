# Novelty check: always-abstain baseline on mixed answerable/unanswerable sets

2026-11-21 · for D58 · dev only, no model run

## Verdict

**Not novel.** The point that a trivial always-abstain policy scores close to (or above) real systems on a mixed set has been published since 2018. Several papers also report the answerable and unanswerable splits separately, or use metrics built to fix it. What SLiM has is not a finding but a reporting duty, plus one cheap analysis that protects H1.

## (1) Has the "always-abstain ties/beats models" point been published?

Yes, at least twice, explicitly:

- **Know What You Don't Know: Unanswerable Questions for SQuAD (arXiv 1806.03822)**, Rajpurkar, Jia, Liang, ACL 2018. Dev/test are ~50% unanswerable (dev 5,945 of 11,873; test 4,332 of 8,862). In the paper: "a baseline that always abstains gets 48.9 test F1; existing models are closer to this baseline than they are to human performance." This is our observation, made seven years earlier, on extractive QA.
- **TrustSQL: A Reliability Benchmark for Text-to-SQL Models with Diverse Unanswerable Questions (arXiv 2403.15879)**, Lee, Chay, Cho, Choi (KAIST). Includes an **Abstain-All** baseline whose score "reflects the ratio of UnANS in the dataset" (~50%). Under a penalty for wrong answers, no method tested, including SOTA LLMs with recent prompting, managed to beat Abstain-All, "a simple baseline that never answers any question". This is the strongest prior art: structured/table-adjacent, LLM-era, trivial baseline beats every system.
- **Knowing When Not to Answer: Evaluating Abstention in Multimodal Reasoning Systems (arXiv 2604.14799)**, Madhusudhan, Yadav, Lacoste (ServiceNow). Uses Always-Abstain, Never-Abstain and Random-Abstain as "degenerate anchors" bounding the trade-off; reports AAC (answerable accuracy) and UAC (unanswerable accuracy) separately plus an extended MCC. Some multi-agent configurations score below Random-Abstain on MCC. Multi-agent (AutoGen), not tool-using, not finance.

Checked and did **not** make the trivial-baseline point (but are relevant):

- **AbstentionBench: Reasoning LLMs Fail on Unanswerable Questions (arXiv 2506.09038)**, Kirichenko et al. (FAIR), NeurIPS 2025 D&B. Main metric is abstention recall, with precision/F1 "to account for over-abstention"; answer accuracy judged separately. No always-abstain baseline discussed (recall alone would reward it). Key finding useful for us: reasoning fine-tuning lowers abstention ~24% on average.
- **GRACE: Reinforcement Learning for Grounded Response and Abstention under Contextual Evidence (arXiv 2601.04525)**, Zhao et al. QASPER + HotpotQA, Qwen3-4B / Llama3.1-8B. Reports answerable and unanswerable columns separately, plus overall Accuracy and **Balanced Accuracy**. Discusses over-abstention (TrustAlign "overly conservative") but no trivial baseline. English, retrieval QA, no tables, no finance.
- **DeclineCraft: A RAG Abstention Benchmark for Jointly Measuring Combined Retrieval and Parametric Knowledge (arXiv 2610.28340)**, Thakur, Saparov, Ribeiro. 700 answerable / 300 unanswerable; Correct Abstention Rate on unanswerable only, Answerable Attempt Rate and Answer Accuracy on answerable only, plus a Balanced F1 and an appendix on class imbalance. Minecraft wiki domain.
- **When2Call (arXiv 2504.18851)**, NVIDIA. Tool-calling abstention (call / ask / refuse); uses macro F1 precisely because accuracy hides models that never pick "unable to answer". No trivial baseline reported. Closest *agent/tool* work.
- **Unanswerability Evaluation for Retrieval Augmented Generation (arXiv 2412.12300)**, Peng et al., ACL 2025 (UAEval4RAG). Unanswered ratio, acceptable ratio, and (v3) a weighted joint score of correctness on answerable + acceptable ratio on unanswerable.
- **RealFin: How Well Do LLMs Reason About Finance When Users Leave Things Unsaid? (arXiv 2602.07096)**. Finance, premises removed; models guess. Abstract only checked for scoring; no trivial baseline mentioned.
- Finance/table QA benchmarks (**TAT-QA, arXiv 2105.07624**; **T2-RAGBench, arXiv 2506.12071**; FinanceBench) have no unanswerable items, so the issue never arises there. Tab-CQA (ACL 2023 Industry, Chinese financial tables) has unanswerable items; no trivial-baseline analysis found.

Gap that remains: nobody has made the point for **small tool-using agents on financial filings in Hebrew**. That is a domain transfer of a known point, not a contribution.

## (2) Prior work on separate splits and fixing metrics

Well established; pick from these rather than invent:

- **Separate splits:** SQuAD 2.0's official eval script reports HasAns and NoAns scores separately (the paper itself only gives totals); GRACE, DeclineCraft, 2604.14799 (AAC/UAC) all report per split.
- **Balanced accuracy** (mean of per-split accuracies): GRACE. Always-abstain = 50% by construction, regardless of the ratio.
- **Penalised reliability score:** TrustSQL (correct = 1, correct abstain = 1, abstain on answerable = 0, wrong answer = -c, c in {0, 10, N}). Also **Effective Reliability** (correct minus incorrect answers), surveyed in **Know Your Limits: A Survey of Abstention in Large Language Models (arXiv 2407.18418)**, TACL, which lists abstention accuracy/precision/recall/F1, coverage, reliable accuracy, effective reliability, AURC and C@Acc. The survey recommends reporting task and abstention metrics side by side but does not raise the trivial-baseline issue.
- **Reliability with truthfulness and helpfulness:** **Rejection Improves Reliability: Training LLMs to Refuse Unknown Questions Using RL from Knowledge Feedback (arXiv 2403.18349)**, Xu et al. (definitions not re-read here).
- **Framing for the opposite failure:** **Why Language Models Hallucinate (arXiv 2509.04664)**, Kalai, Nachum, Vempala, Zhang (OpenAI). Under 0-1 grading with abstention never correct, guessing is optimal; they ask benchmarks to penalise confident errors more than abstentions. Our set has the mirror problem (abstention is sometimes correct and cheap), so the incentive flips toward abstaining. Worth one sentence in the paper.

## What D58's numbers look like under these metrics

Balanced accuracy = (answerable acc + unanswerable acc) / 2:

| Run | Answerable (of 45) | Unanswerable (of 15) | Total (of 60) | Balanced acc |
|---|---|---|---|---|
| Always-abstain script | 0 | 15 | 15 | 50.0% |
| Qwen3.5-4B, round 2, base | 17 | 6 | 23 | 38.9% |
| Qwen3.5-4B, round 3, base | 14 | 2 | 16 | 22.2% |
| Qwen3.5-4B, round 3, split | 12 | 6 | 18 | 33.3% |

On balanced accuracy the script **beats** the 4B in every pass, not just ties it. That says the metric choice decides who "wins", which is the general point SQuAD 2.0 and TrustSQL already made. No CIs here: 15 unanswerable items give a 95% CI of roughly +/-25 pp on that split, so the unanswerable column is too small to rank passes.

## (3) Intake and recommendation

**Recommendation: a reporting rule plus one paragraph (and a small table) in paper 1's eval section or appendix. Not its own investigation, not a third paper (D40 bans that anyway).**

Why not its own investigation:
- The core point is 2018 prior art (SQuAD 2.0) and LLM-era prior art (TrustSQL). A reviewer would cite both in one line.
- D33 already rejected abstention as a research question (GRACE). Re-opening it dilutes paper 1's one claim.

Why it still matters for paper 1 (this is the real value):
- **It is a confound for H1.** GRPO with an outcome reward on a set that is 25% "not_in_report" can raise total accuracy by abstaining more. That is a cheap policy shift, not better reading, and it would also move the faithfulness test (an abstaining model does not "follow" an edited cell). AbstentionBench shows the opposite drift for reasoning fine-tuning, so the direction is not known in advance; either way it must be measured. D33's falsifier says "arm 2's accuracy rises"; if that rise is all on the unanswerable split, H1 part 1 is untested, not confirmed.
- So the paragraph is not "we found a trivial baseline", it is "accuracy gains are decomposed into the answerable split and the abstention split, with always-abstain and never-abstain anchors, so no stage's gain can come from changing how often it abstains." That survives a skeptical reviewer and cites SQuAD 2.0 / TrustSQL / GRACE for the metric.

Cheapest experiment (zero GPU, re-scoring outputs that already exist or will exist):
1. For every stage and arm, report answerable acc, unanswerable acc (= correct-abstention rate), abstention rate on answerable (over-abstention), balanced accuracy, each with paired bootstrap CIs, next to the always-abstain and never-abstain anchors.
2. Decompose each arm-vs-SFT accuracy delta into the part from the answerable split and the part from the unanswerable split. Report it for arms 2-4 (D57).
3. Compute the edit-follow rate F only on items the model answered in the unedited run, and report how many were dropped to abstention.

Open decisions for Liran (not mine to make):
- Whether D33's falsifier should use **answerable-split accuracy** (or balanced accuracy) as A instead of total accuracy. I'd recommend answerable-split A plus a guard that unanswerable acc does not drop by more than a margin.
- Whether the test set keeps the 25% unanswerable ratio (fine if fixed and reported; balanced accuracy makes the ratio irrelevant for ranking).
