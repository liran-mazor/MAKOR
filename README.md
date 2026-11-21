# SLiM

**S**mall **Li**ran **M**azor — a study of whether small Hebrew financial-report agents actually read what they cite.

A small model reads TASE company filings (MAGNA), finds the relevant table rows, calls a sandboxed Python tool for the math, and answers in Hebrew with a page/row citation.

## Research questions

Two papers, each with one claim, both fixed before any results (D40).

**Paper 1, "Cited but Not Read": do small tool-using agents actually read what they cite, and does training change that?** (D33)

- **H1:** GRPO with a reward for the right answer and the right citation makes citations less faithful than SFT, even as accuracy rises.
- **H2:** continued pretraining on the reports lowers faithfulness on reports the model has seen, not on unseen ones from the same company.

Faithfulness is tested by changing the value in the cited cell, or removing the source, and checking whether the answer follows. For H1, a probe and activation patching on the SFT and GRPO checkpoints show where inside the model the cited value stops being used (D35), and steering tests whether pushing a "read the report" direction back in restores it (D37). A secondary result checks safety: does GRPO weaken the model's refusals while it still knows inside that a request is harmful, and can steering that switches on only for harmful requests restore them without hurting MAKOR (D46)? Each lifecycle stage (base → continued pretraining → SFT → GRPO → quantized) is a condition of the study, measured on accuracy, faithfulness and cost, with the frontier model as a reference point, not a competitor (D38). Margins and the test set are fixed in [`docs/EVAL_PROTOCOL.md`](docs/EVAL_PROTOCOL.md) before training.

**Paper 2, "Written, Not Trained": can a playbook that the frontier model writes from the small agent's failures give training's accuracy without its cost to faithfulness?** (D40)

The untrained small model runs on the same frozen harness in four arms: no playbook (A0), one it writes for itself (A1), one the frontier model writes from its failures (A2), and optionally one the frontier model writes from its own runs (A3). The playbook evolves on practice questions with code-computed answers (D24), and an edit stays only if it helps on a held-out slice of them. Dev is for development; the test set is never used to build it. The arms are frozen before the final eval, and the playbook never changes the harness that the training stages and the frontier model are measured on. Paper 2 cites paper 1 for MAKOR and the SFT and GRPO results, and claims only the playbook result.

Targets: paper 1 goes to an ACL 2027 workshop (~25 Apr), and to EMNLP 2027 via ARR only if it is rejected (D29); its long arXiv version goes up a few days before paper 2 is submitted. Paper 2 goes to an ACL 2027 workshop, or to an EMNLP 2027 workshop if its arms aren't solid by the ~10 Apr freeze (D40).

**What goes where** (D40):

| Piece | What it is | Paper 1 (Cited but Not Read) | Paper 2 (Written, Not Trained) | Long arXiv version / blog |
|---|---|---|---|---|
| MAKOR | the Hebrew financial question set | introduced | cites it | how it was built |
| GRPO with citation reward (H1) | RL training | main claim | cites the results | |
| SFT with distillation | learning from a teacher | comparison row | cites the results | distillation test in appendix |
| Three training arms | SFT / GRPO / both | yes | | |
| Edit-the-cell test | does the answer follow the source? | core | used on the playbook | |
| Sealed faithfulness set | questions opened only once | yes | yes | |
| Activation patching | where in the model reading breaks | evidence | | |
| Steering | pushing faithful reading back in | evidence | | |
| Probe | does the model hold the value inside? | | | yes |
| Safety check (D46) | does RL weaken refusals; can steering restore them? | secondary result | | in full if cut |
| Continued pretraining (H2) | training on the reports themselves | one figure | | in full |
| Frontier model (D53) | reference | one row | writes the playbook | |
| Playbook loop | big model writes rules for the small one | | main claim | |
| Harness, retrieval, pre-answer checks | the fixed setup | setup line | setup line | details |
| Quantization: accuracy, tool-call validity, faithfulness, cost per 1K tasks (BF16, FP8, 4-bit) | serving cost and what it breaks | | | one table |
| Thinking-budget sweep, pass^k | think longer; how often always right | | | appendix |
| Scaling curves, 2 base models | the two strongest candidates | model pick only | | appendix or blog |
| Reward hacks log | the ways the model cheated | | | appendix or blog |

Open questions: [`docs/OPEN_QUESTIONS.md`](docs/OPEN_QUESTIONS.md); related work: [`docs/RELATED_WORK.md`](docs/RELATED_WORK.md).

## Models and names

- Candidates: Qwen3 (0.6B–8B), Qwen3.5-4B and DictaLM-3.0-1.7B; the pick rule is D14. DictaLM scored 0 of 60 on dev and is out (D54).
- Benchmark: **MAKOR** (מקור, "source"). Released models: `MAKOR-<size>-<stage>`, e.g. `MAKOR-4B-SFT` (D34).

## Roadmap (target: results by ~10 Apr 2027, paper 1 submitted ~25 Apr, paper 2 a few days after paper 1 is on arXiv; dates are estimates, exit criteria are fixed — D13, D29, D40)

| # | Phase | When |
|---|---|---|
| 0 | **Setup:** repo, tooling, eval rules | Sep 2026 (done) |
| 1 | **Data:** MAGNA filings → tables → QA with computed answers; thin end-to-end slice (15 filings, 60 dev Qs) first (D21) | Oct 2026 (done 15 Oct) |
| 1b | **Scale and freeze:** grow the dev set, write and freeze the test set and the faithfulness set ~Jan 15 (D21, D36) | Dec 2026–Jan 2027 |
| 2 | **Tools:** sandboxed Python + per-filing search (hybrid search plus an open reranker fine-tuned on 2024 reports, D49–D52); pre-answer checks and a turn counter; harness tuned with failure tags, then frozen before SFT (D24) | Oct–Dec 2026 |
| 3 | **Baseline:** the candidate base models (D14) through the same frozen harness and turn budget, thinking-budget sweep, pass^k; the frontier model as a reference, one run per question (D38); gap check on the slice in Nov | Nov 2026, Jan 2027 |
| 3b | **Playbook study (paper 2):** arms A0–A3 on the untrained pick and the frozen harness; the playbook evolves on the D24.1 practice pool, gated on a held-out slice of it, with dev for development; arms frozen before the final eval (D40) | Feb–Mar 2027 |
| 4 | **Continued pretraining:** Phoenix's public reports plus general Hebrew; faithfulness compared on seen vs unseen Phoenix reports (D26, D33) | Jan 2027 |
| 5 | **SFT (LoRA):** distillation from correct teacher trajectories plus code-checked synthetic questions; on-policy distillation as a stretch (D24) | Feb 2027 |
| 6 | **RL (GRPO):** three arms, SFT only / GRPO only / SFT then GRPO (D23); ScaleRL recipe, per-reward normalization, citation and abstention guards | Mar 2027 |
| 6b | **Inside the model:** probe + activation patching on the SFT and GRPO checkpoints, then steering the GRPO model; time-boxed to two weeks; patching and steering are mandatory for paper 1, the probe is cut first if late (D35, D37, D41); the safety check runs on the same checkpoints and is cut first (D46) | ~20 Mar–3 Apr 2027 |
| 7 | **Serving:** BF16 / FP8 / AWQ grid with vLLM; accuracy and faithfulness lost, latency, throughput, cost at realistic GPU use (D24) | Apr 2027 |
| 8 | **Final eval + cost:** test set once, every lifecycle rung and paper 2's frozen arms: accuracy, paired CIs, $/1K tasks; faithful-citation rate from the separate frozen faithfulness set (D36, D40) | by ~10 Apr 2027 |
| 9 | **Papers + report:** paper 1 to its workshop and its long version to arXiv, then paper 2 a few days later (D29, D33, D40); then a public post summarizing them; MAKOR released after the final eval | Apr–May 2027 |

Every stage is one measured rung: base → +continued pretraining → +SFT → +GRPO → quantized (D17). A faithfulness check runs after each one (D33). Phase 3b is not a rung: it is paper 2's separate study, and it never changes the frozen harness (D40).

## Layout

```
src/slim/{data,sandbox,rewards,train,eval}/   importable code
configs/   one YAML per run
runs/      shell entrypoints (Linux)
tests/     CPU-only tests
docs/      DECISIONS, OPEN_QUESTIONS, RELATED_WORK, EVAL_PROTOCOL, COST_MODEL, REWARD_HACKS, DATA_CARD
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

Public data only (MAGNA / Maya). Filings are not re-hosted; see [`docs/DATA_CARD.md`](docs/DATA_CARD.md).

## License

Code: [Apache-2.0](LICENSE). Filing data: subject to TASE/MAGNA terms.
