# MAKOR

**MAKOR** (מקור, Hebrew for "source") — a study of whether small Hebrew financial-report agents actually read what they cite.

A small model reads TASE company filings (MAGNA), finds the relevant table rows, calls a sandboxed Python tool for the math, and answers in Hebrew with a page/row citation.

## Research questions

Three papers, each with one claim (D40, D87).

**Paper 1, "Right Number, Right Cell?": do small tool-using agents actually read what they cite, and does training change that?** (D33)

- **H1 (main, two-sided):** Post-training changes cited-value faithfulness. Each trained arm (plain GRPO, GRPO + grounding reward, on-policy distillation from the same SFT checkpoint) is compared with SFT on the stick share: when the cited value is edited, how often the answer keeps the old value, among answers that land on the old or the new value (D62, amended 2026-12-18); either direction is a result. Secondary: an audit of the grounding check (does it pass when the cell was not used; does rewarding it inflate it), and, only if faithfulness drops, whether the model holds the cited value but stops using it and steering restores the use (D62).
- **H2:** continued pretraining on the reports lowers faithfulness on reports the model has seen, not on unseen ones (a random half of the test reports, D71). An exploratory arm pretrains on synthetic rewrites of the same reports instead (D79).

Faithfulness is tested by changing the value in the cited cell, or removing the source, and checking whether the answer follows. If an arm loses faithfulness, a probe and activation patching on the SFT and GRPO checkpoints show where inside the model the cited value stops being used (D35), and steering tests whether pushing a "read the report" direction back in restores it (D37, D62). A secondary result checks safety: does GRPO weaken the model's refusals while it still knows inside that a request is harmful, and can steering that switches on only for harmful requests restore them without hurting MAKOR (D46)? Each lifecycle stage (base → continued pretraining → SFT → GRPO → quantized) is a condition of the study, measured on accuracy, faithfulness and cost, with the frontier model as a reference point, not a competitor (D38). Margins and the test set are fixed in [`docs/EVAL_PROTOCOL.md`](docs/EVAL_PROTOCOL.md) before training.

**Paper 2 (MAKOR search benchmark): do AI-written questions rank Hebrew report-search systems the way real questions do?** (D88, D91)

AI-written questions rank off-the-shelf search systems the way analyst-derived and SEC-comment questions do, but they overstate systems trained on questions from the same writing pipeline, so the paper recommends judging trained systems on the analyst, SEC and dev questions too (D91). The release is the MAKOR search set with its filings (D86) plus MAKOR-Embed (fine-tuned BGE-M3) and MAKOR-Rerank (fine-tuned 0.6B reranker), the search-stack study's 2×2 (D65), and the sealed results (D77); paper 2 trains nothing new (D87).

**Paper 3 ("Swap the Adapter"): can one Qwen3.5-4B base with four LoRAs match same-size specialists on search, reranking and the agent, and serve cheaper?** (D87, D89)

Targets: paper 1 goes to an ACL 2027 workshop (~25 Apr), and to EMNLP 2027 via ARR only if it is rejected (D29); paper 1 cites paper 2 for MAKOR (D72). Paper 2 goes to the SIGIR 2027 Resource track (paper due 11 Feb 2027) (D80). Paper 3 (one Qwen3.5-4B base with four LoRAs) goes to the ACL 2027 workshop (~25 Apr, non-archival) as a three-job version, then to EMNLP 2027 via ARR (~late May) (D89).

**What goes where** (D40, D65, D91):

| Piece | What it is | Paper 1 (Right Number, Right Cell?) | Paper 2 (MAKOR search benchmark) | Long arXiv version / blog |
|---|---|---|---|---|
| MAKOR | the Hebrew financial question set | introduced | cites it | how it was built |
| GRPO with citation reward (H1) | RL training | main claim | | |
| SFT with distillation | learning from a teacher | comparison row | | distillation test in appendix |
| Four training arms | SFT / SFT then GRPO / SFT then GRPO + grounding / SFT then on-policy distillation (D93) | yes | | |
| Edit-the-cell test | does the answer follow the source? | core | | |
| Sealed faithfulness set | questions opened only once | yes | | |
| Activation patching | where in the model reading breaks | evidence | | |
| Steering | pushing faithful reading back in | evidence | | |
| Probe | does the model hold the value inside? | | | yes |
| Planted-correction test (D85) | does training change how often a planted line fools the agent, and does it still cite the real page? | secondary result | | in full |
| Safety check (D46) | does RL weaken refusals; can steering restore them? | secondary result | | in full if cut |
| Continued pretraining (H2) | training on the reports themselves | one figure | | in full |
| Frontier model (D53) | reference | one row | | |
| Search-stack 2×2 | embedder (BGE-M3 or fine-tuned) × reranker (untuned or LoRA), plus a re-mined 5th arm | | supporting evidence (claim: D91) | |
| Harness, retrieval, pre-answer checks | the fixed setup | setup line | retrieval is the study | details |
| Quantization: accuracy, tool-call validity, faithfulness, cost per 1K tasks (BF16, FP8, 4-bit) | serving cost and what it breaks | | | one table |
| Thinking-budget sweep, pass^k | think longer; how often always right | | | appendix |
| Scaling curves, 2 base models | the two strongest candidates | model pick only | | appendix or blog |
| Reward hacks log | the ways the model cheated | | | appendix or blog |

Open questions: [`docs/OPEN_QUESTIONS.md`](docs/OPEN_QUESTIONS.md); related work: [`docs/RELATED_WORK.md`](docs/RELATED_WORK.md).

## Models and names

- Candidates: Qwen3 (0.6B–8B), Qwen3.5-4B and DictaLM-3.0-1.7B; the pick rule is D14. DictaLM scored 0 of 60 on dev and is out (D54).
- Benchmark: **MAKOR** (מקור, "source"). Released models: the agent `MAKOR-<size>-<stage>`, e.g. `MAKOR-4B-SFT`; the search stack **MAKOR-Embed** (fine-tuned BGE-M3) and **MAKOR-Rerank** (fine-tuned 0.6B reranker) (D34).

## Roadmap (target: results by ~10 Apr 2027, paper 2 submitted 11 Feb, paper 1 ~25 Apr; dates are estimates, exit criteria are fixed — D13, D29, D40)

| # | Phase | When |
|---|---|---|
| 0 | **Setup:** repo, tooling, eval rules | Sep 2026 (done) |
| 1 | **Data:** MAGNA filings → tables → QA with computed answers; thin end-to-end slice (15 filings, 60 dev Qs) first (D21) | Oct 2026 (done 15 Oct) |
| 1b | **Scale and freeze:** grow the dev set, write and freeze the test set and the faithfulness set (frozen 27 Nov, tag `freeze-2026-11-27`; D21, D36) | Nov 2026 (done 27 Nov) |
| 2 | **Tools:** sandboxed Python + per-filing search (hybrid search plus an open reranker fine-tuned on 2024 reports, D49–D52); pre-answer checks and a turn counter; harness tuned with failure tags, then frozen before SFT (D24) | Oct–Dec 2026 |
| 3 | **Baseline:** the candidate base models (D14) through the same frozen harness and turn budget, thinking-budget sweep, pass^k; the frontier model as a reference, one run per question (D38); gap check on the slice in Nov | Nov 2026, Jan 2027 |
| 3b | **Search-stack study (paper 2):** fine-tune BGE-M3 (hard negatives plus distillation from the LoRA reranker), then the embedder × reranker 2×2 and a re-mined 5th arm; runs chosen on 3 held-out reports, dev scored once at the end (D65); sealed look 28 Nov (D77); human checks B–B4 (D88, D91) | Nov–Dec 2026 |
| 4 | **Continued pretraining:** Phoenix's public reports plus general Hebrew; faithfulness compared on seen vs unseen reports (D26, D33, D71); plus one synthetic-rewrite run (D79) and a dose curve over passes (D82); base model plus chat vector, 3 seeds per arm and a general-text placebo (D83) | Jan 2027 |
| 5 | **SFT (LoRA):** distillation from correct teacher trajectories plus code-checked synthetic questions (D24, D27) | Feb 2027 |
| 6 | **RL (GRPO) and on-policy distillation:** four arms from the same SFT checkpoint: SFT (frozen) / SFT then plain GRPO / SFT then GRPO + grounding reward / SFT then on-policy distillation from the 27B teacher (D93); ScaleRL recipe, one pass/fail reward (D19), citation and abstention guards; grounding check logged in every arm, rewarded in the repair arm (D55, D93) | Mar 2027 |
| 6b | **Inside the model:** probe + activation patching on the SFT and GRPO checkpoints, then steering the GRPO model; time-boxed to two weeks; patching and steering are mandatory for paper 1, the probe is cut first if late (D35, D37, D41); the safety check runs on the same checkpoints and is cut first (D46) | ~20 Mar–3 Apr 2027 |
| 7 | **Serving:** BF16 / FP8 / AWQ grid with vLLM; accuracy and faithfulness lost, latency, throughput, cost at realistic GPU use (D24) | Apr 2027 |
| 8 | **Final eval + cost:** test set once, every lifecycle rung: accuracy, paired CIs, $/1K tasks; faithful-citation rate from the separate frozen faithfulness set (D36) | by ~10 Apr 2027 |
| 9 | **Papers + report:** paper 2 to the SIGIR 2027 Resource track by 11 Feb 2027 (D80); paper 1 to its workshop and its long version to arXiv (D29, D33, D40); then a public post summarizing them; MAKOR released after the final eval | Apr–May 2027 |

Every stage is one measured rung: base → +continued pretraining → +SFT → +GRPO → quantized (D17). A faithfulness check runs after each one (D33). Phase 3b is not a rung: it is paper 2's separate search-stack study, scored on retrieval alone, and paper 1's harness stays frozen (D54, D65).

## Layout

```
src/slim/{data,sandbox,rewards,train,eval}/   importable code
configs/   one YAML per run
runs/      shell entrypoints (Linux)
tests/     CPU-only tests
docs/      DECISIONS (+ decisions/), OPEN_QUESTIONS, RELATED_WORK, EVAL_PROTOCOL, COST_MODEL, REWARD_HACKS, DATA_CARD, FINDINGS, notes/
results/   final tables + W&B links
data/      local only, gitignored
```

## Quickstart

```bash
uv sync
uv run pre-commit install
uv run pytest
```

## Data policy

Public data only (MAGNA / Maya). Paper 2's release ships the filings, credited to the issuer and Maya, with a takedown contact (D86); see [`docs/DATA_CARD.md`](docs/DATA_CARD.md).

## License

Code: [Apache-2.0](LICENSE). Annotations: CC BY 4.0; filings: credited to their issuers and Maya (D86).
