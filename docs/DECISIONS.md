# Decisions

Index only: one line per decision, oldest first. Each live decision is in full in `docs/decisions/D<n>.md` (what we chose, why, and any evidence with its error bar and run ID); superseded ones are kept here as one line.
To add a decision, write `docs/decisions/D<n>.md` with the next number and add one line below; to amend one, add a dated **Amended** note to its file. Papers are cited by arXiv ID; the pre-split full text is in this file's git history.

## Setup (Sep 2026)

- **D1** Repo layout: `src/` package · live · tests import the installed package.
- **D2** Python tooling · live · uv, ruff, pytest, Python 3.12.
- **D3** Experiment tracking and logging · live · W&B; every run logs config, SHA, seed; all RL rollouts kept.
- **D4** License: Apache-2.0 · live · code only; data under TASE/MAGNA terms.
- **D5** Documentation · live · everything a reviewer must trust is versioned in the repo.
- **D6** Report charts · live (amended by D38) · cost, compute-scaling and data-scaling charts; dev only.
- **D7** Results-table metrics · live · six metrics incl. citation accuracy and hallucination rate; grader as built.
- **D8** No GSM8K warmup · live · near-saturated, gives GRPO no signal.
- **D9** Both models, scaling on the winner · live (amended by D14) · scaling curves on the stronger model only.
- **D10** Timeline · superseded by D13 and D29 · sequencing replaced by slice-first (D13); dates moved to results by ~10 Apr 2027 (D29).
- **D11** Continued pretraining: parked, conditional · superseded by D17 and D26 · now a measured rung on public Phoenix filings.
- **D12** Task scope: lookup + computed metrics · live (amended by D38) · one analyst workflow, verifiable numeric answers.
- **D13** Slice first, parallel tracks, fixed exit criteria · live · thin end-to-end slice first; test set frozen ~15 Jan 2027.
- **D14** Model pick rule, set before any numbers · live · smallest model clearly above zero and within noise of the best.
- **D15** Slice filings: 15 from Maya, manifest committed · live · 60 dev questions (45 computed, 15 unanswerable).

## Method (Oct 2026)

- **D16** Reasoning mode: on by default, its cost measured · live · thinking tokens count toward cost.
- **D17** Full-lifecycle ablation ladder · live (supersedes D11; corpus rule superseded by D26) · each stage a measured rung.
- **D18** Lifecycle logging and the ladder chart · live · capture everything a run produces only once.
- **D19** RL method: GRPO with checker rewards · live · no critic; every answer checkable, so no DPO.
- **D20** Slice tools, source kinds, how the parser is chosen · live (parser settled by D45) · search, read_page, python.
- **D21** Phase 1 split into 1 and 1b · live · slice done 2026-10-15; scale-and-freeze phase to ~15 Jan.
- **D22** Parser matching rule, set before any parser output · live · three levels: found, beside label, full cell.
- **D23** Three training arms (arXiv 2609.17848) · live · SFT only, GRPO only, SFT then GRPO. Arms redrawn by D57 (GRPO only to Q3).
- **D24** Research additions mapped to current practice · live (D24.4 amended by D38; D24.5 superseded by D26) · sub-items D24.1–D24.9.
- **D25** Ingestion: label pages, vision once on chart and image pages · live · offline, cached, same parse for every model.
- **D26** Continued pretraining on public Phoenix filings, seen and unseen slices · live · supersedes D24.5 and D17's corpus rule.
- **D27** SFT uses logit distillation from a same-tokenizer teacher · live · top-k KL; Qwen3.6-27B if Qwen3.5-4B is picked.
- **D28** Publication target: ACL/EMNLP 2027 workshop, plus arXiv · live in part · release rule stands; question replaced by D33, venue by D29/D40, approval by D44.

## Research framing (Nov 2026)

- **D29** Two publication targets, in sequence; results by ~10 Apr 2027 · live (scoped to paper 1 by D40) · ACL workshop first, EMNLP via ARR if rejected.
- **D30** Second annotator on the test set · dropped 2026-11-26 · replaced by three model checks plus Liran's hand check of flagged rows; a limitation in the paper.
- **D31** Citation faithfulness: one test, no separate track before the paper · superseded by D33 and D35 · faithfulness became core (D33) and interpretability moved into the paper (D35, D41).
- **D32** TASE reply on the remaining downloads · live · 75 reports cleared; redistribution not confirmed.
- **D33** Research framing: citation faithfulness · live · paper 1's question, H1 and H2.
- **D34** Names: MAKOR names the project (repo renamed from SLiM 2026-11-25), the benchmark the benchmark and every released model (MAKOR-4B-*, MAKOR-Embed, MAKOR-Rerank) · live · keeps review double-blind.
- **D35** Interpretability in the paper: probe and patching, two checkpoints · live (fallback replaced by D41) · SFT vs SFT-then-GRPO.
- **D36** A frozen faithfulness set for the final numbers · live · separate sealed set, used once. Frozen early, 2026-11-27 (tag `freeze-2026-11-27`).
- **D37** Steering added to the inside-the-model test · live · mean-difference "read the report" direction.
- **D38** GPT-5.5 is a reference, not a competitor · live (amended by D53) · same harness, run once; cost estimate.
- **D39** Index each page with cheap labels and a context line · live · contextual retrieval; result in D49.
- **D40** Publication plan: two papers, no third · live (paper 2 replaced by D65) · paper 1 faithfulness, paper 2 playbook vs training.
- **D41** Patching and steering are mandatory for paper 1 · live · cut order if phase 6 runs late.
- **D42** Table parser check on unseen pages · live as evidence · Docling + fix 8/30 full cells (14–44%), failed the 12/30 bar.
- **D43** Reading check: does the table parser change a small model's answers? · superseded by D45 · dropped before reporting; Docling + fix chosen for every text page.
- **D44** No Phoenix approval sought · live · closes Q6.
- **D45** Docling + word-order fix is the parser for every page with text · live · same text for every model; vision only for charts.
- **D46** Safety check on the trained agents · live · secondary result in paper 1; refusals and conditional steering.
- **D47** Vision on chart and image-only pages: Claude Sonnet 5.5 with zoom crops · live · 13/30 full cells vs 0 for Docling.
- **D48** Hebrew press pitch only after submission, arXiv and MAKOR release · live · one outlet at a time.
- **D49** Search tool: hybrid search with context lines, then Qwen3-Reranker-4B · live (step 2 amended by D52) · dev hit@10 0.76, +0.15 [+0.03, +0.27].
- **D50** Fine-tune a small open reranker (0.6B) · live as evidence · bar missed (0.69 vs 0.76); Cohere ties the open 4B.
- **D51** Sandbox and harness v0, before tuning · live · audit-hook sandbox, own harness loop.
- **D52** Training recipe for the 4B reranker · live · LoRA 4B dev hit@10 0.84, +0.08 (+0.02 to +0.15); replaces the untuned 4B.
- **D53** The frontier reference is picked at the final eval, not now · live · pick ~Feb 2027; GPT-5.5 stands in for dev.
- **D54** Harness model: Qwen3.5-4B; first harness tuning round on dev · live · correctness fixes kept; search is the main failure.
- **D55** Grounding check: the numbers used must come from the cited row · live · logged every stage, not rewarded; plus a verbalization side metric; optional repair run (Q3).
- **D56** On-policy distillation becomes a fourth training arm for paper 1 · live · SFT then OPD, matched to SFT then GRPO; cost estimate gates it.
- **D57** Sandbox outer wall: nsjail around the audit-hook child · live · 36/36 escape tests pass on a Linux VM; cannot start inside Modal (gVisor) or a RunPod pod (2026-11-24: "Couldn't launch the child process", 7 of 36 tests fail); the RL box must be a full VM.
- **D57** Paper 1 design: cause plus repair · live · SFT / SFT→GRPO / SFT→GRPO+grounding / SFT→OPD; H1 reworded; GRPO only moves to Q3.
- **D58** Phase 3 baseline: a no-model script ties the 4B on dev · live · always-abstain scores 15/60; report answerable and unanswerable separately.
- **D59** Score answerable only; keep 25% unanswerable in test; one paragraph in paper 1 · live · amends D7, EVAL_PROTOCOL, D33 falsifier.
- **D60** Cell-edit faithfulness test: edits built for dev · live · 43/45 questions, 6 conditions; all 12 totals that include the cell move with it; 2 questions flagged deep. First run (24/11): 13 items qualify; cite gap +42 / +48 pts on consistent edits, +14 isolated; closed book 0/39.
- **D61** Model pick: Qwen3.5-4B · live · k=3 on dev, answerable 15.7/45 vs 8B 5.7/45, +22.2pp (CI 12.6 – 32.6pp); Gemma 4 E4B check 1/12: dev macro 27.1% vs 39.1%, −12.0 pts (CI −16.8 – −7.2), pick stands; HEBATRON check 5/12: 0.7% (CI 0.1 – 1.4), it cannot drive the tool loop.
- **D62** Paper 1 claims: two-sided main claim, check audit, conditional mechanism · live · cite gap vs SFT per arm, Holm; replaces D57's H1 wording and D33's falsifier; three failure cases (never read / read but lost / held but unused), only the third steered.
- **D63** One eval with tagged segments (one page, two pages, unanswerable, cross_company) · live · cross_company (15 dev Qs over five filings each) is for the search paper only; phoenix_2026_Q2 relabeled phoenixgamma.
- **D64** Paper 1 runs cross_company too: multi-report harness mode · live · amends D63 and D54; one-report questions keep the round-2 prompt and tools, so earlier results stand.
- **D65** Paper 2 is the Hebrew search-stack study (embedder × reranker); fine-tune BGE-M3 with hard negatives plus reranker distillation · live · replaces D40's paper 2; three off-the-shelf embedders lost to BGE-M3 by 6–7 pts recall@20; 2×2 filled (24/11, 9 seed pairs): on 50 pages 0.754 → 0.844 (reranker) → 0.860 (both), on 20 pages the embedder adds ~5.5 pts. Step 9 (25/11): 356 targeted vs 356 random extra questions on the 0.6B, 0.853 vs 0.855 (CI −0.009 – +0.005), neither beats no extra data. Step 10: embedder data curve, 100% − 50% recall@20 +0.010 (CI +0.002 – +0.019), down from +0.026 for 50% − 25%; more questions still help, with shrinking returns.; industry benchmark: MAKOR-Embed beats Gemini Embedding 2 by 7.1 pts r@10 and MAKOR-Rerank beats Cohere rerank-v5.0-pro by 4.7 (8B models dropped)
- **D66** Thinking on, capped at 512 tokens per step, Qwen's model-card sampling · live · thinking off -9.8 pts (CI -15.7 – -4.0); cap 512 -2.7 pts (CI -8.7 – 3.3) for 24% fewer tokens. Round-3 baseline 38.7% (CI 30.7 – 48.6), 13/75 right on all 3 tries (regraded, D68).
- **D67** Paper 1's search uses the trained embedder (D65 run b) · live · dev hybrid recall@20 0.816 → 0.897, recall@50 unchanged (0.966); reranker reads the top 20, not 50 (2.5× less scoring); embedder + D52 reranker frozen for paper 1, lands with the round-3 freeze. Live: +0.4 pts end accuracy (CI -4.3 – 5.8), half the time.
- **D68** Grader: percent vs ratio, which-company from the ranking · live · audit 46/50 agree (92.0%, CI 81.2 – 96.8%); two bugs fixed, saved runs regraded, only wrong → right flips (6–11 per 225); amends D54.
- **D69** Dev grows to 200: mix locked before writing · live · one page 40 / two pages 75 / unanswerable 50 / cross-company 35; ~25 new filings before Aug 2026; written from the filings, never from failures. Done 2026-11-25: 23 new filings, second-model check on every draft; round-3 baseline on 200, macro average 39.1% (CI 33.6 – 44.7), unanswerable 22.0% the weakest segment.
- **D70** Search reranker: the trained 0.6B replaces the 4B for every stage · live · dev macro 39.8% vs 39.1% (paired +0.6 pts, CI -4.1 – 5.5), inside the pre-set 3-pt rule; this run is the new base-model reference.
- **D71** Test set: 25 Q3 2026 reports, ~230 questions, half seen in continued pretraining · live · random split within groups from a fixed seed, Phoenix seen, never-seen issuers split evenly and reported alone; Phoenix 2023–2024 reports join the corpus; frontier reference gets a closed-book contamination check; amends D26.
- **D72** Paper 2 to ACL 2027 via ARR, 4 Jan 2027, ahead of paper 1 · venue replaced by D80 · end-to-end test, unseen companies, error analysis on dev; sealed search-only look; release MAKOR search set + MAKOR-Embed/Rerank; Findings fallback
- **D73** Paper 2 end-to-end test on dev: same untrained 4B agent, untrained search stack vs MAKOR-Embed + MAKOR-Rerank · live · 200 dev questions × 3 samples, accuracy and right-page citation, paired CI; Gemini + Cohere arm only if keys stay off the pod; result (Modal, gVisor in place of nsjail): MAKOR stack +5.1 pts answer accuracy (CI 0.2 – 10.0), +9.3 pts abstention on unanswerable; Gemini + Cohere 40.3%, between the two, not clearly apart from either
- **D74** Release without report text: questions, answers, page numbers under CC BY 4.0 plus a MAYA download script · replaced by D86 · closes Q7; public filings are not free to redistribute
- **D75** Paper 2 arms frozen for the sealed test · live · search 2×2 + industry rows + Gemini/Cohere; end-to-end 3 arms; MAKOR-Embed seed 13, MAKOR-Rerank 06b-s0; empty search is a tool error for every arm; sealed run is both search-only and end-to-end (Liran); paper 1 never uses the sealed numbers, cites its untrained number from paper 2
- **D76** Faithfulness questions: one page, two numbers, same table allowed, tagged `same_table` / `two_tables` · live · ~45 per report, ~900 over 20; reported overall and per tag; amends D15's two-table rule for this set only; written 2026-11-26: 807 (145 two_tables) after strict rebuild rule; final copy check 2026-11-27: 738 (133 two_tables); edits built and scoring fixed 2026-11-27 (page-only edit judged by the cited page, x1.6 apart)
- **D77** Sealed search set enlarged and sealed-run logging (amends D75) · live · 491 search-only questions on the 24 sealed reports (265 two-page), written like the 504 held-out; search on 615, agent on 711; full rankings logged; reranker also on 50; BM25-only and multi-vector rows; report-level bootstrap; nDCG@10, MRR@10, all-gold@10, value-found@10; agent queries replayed; sealed result 28/11: search stack +10.8 r@10 (CI 7.7 – 14.1), agent +3.4 (CI −0.4 – 7.0, not shown)
- **D78** Dev filings in the continued-pretraining corpus: Phoenix's only · live · Phoenix 2025 FY, 2026 Q1, 2026 Q2 in; other issuers' dev filings out (Phoenix Gamma included, an unseen issuer); Phoenix dev items reported apart on dev; SFT questions on Phoenix dev pages to be recorded; clarifies D26
- **D79** Synthetic-rewrite arm for continued pretraining (exploratory, paper 1) · live · public-checkpoint check 1/12: EntiGraph follows edits 95.3% vs base 99.0% (−3.7 pts, CI −6.3 – −1.4), WikiExpert −1.0 (CI −3.6 – +1.7); stays a small arm, no standalone paper · same documents rewritten by a model, token-matched to the raw run, every number checked against its page; scored at this stage only; two-sided contrasts vs raw on seen reports and on the seen-unseen gap; side result, not the headline; seeds a standalone paper if it shows a signal; amends D33
- **D80** Paper 2 to the SIGIR 2027 Resource track (abstract 4 Feb, paper 11 Feb 2027), not ACL via ARR · live · ARR now needs a qualified voucher or goes to a lottery; SIGIR resource track has no lottery, single-anonymous; release live by 11 Feb; replaces D72's venue
- **D81** Pairing audit of the 220 test set; new mismatched-pair segment · live · 164 value questions checked for same entity, period and scope by two blind checkers, Liran confirms; confirmed finds move (never repaired) to a `mismatched` segment, topped up to ~30 written blind; pass = flags the mismatch, abstains or uses the matching pair; reported alone; faithfulness set not audited; result 30/11: 3 flagged, 2 confirmed and moved, mismatched filled to 30, expert review 1/12 leaves 26 (audit finds dropped too), subtlety tag 1–3 fixed before any run; test set 244; amends D71, D36
- **D82** Dose curve for continued pretraining (exploratory, paper 1) · live · raw run scored after 0, 1, 2, 4, 8, 16 passes (D83); WSD with short decay branches; primary test the slope of F vs log2(passes+1), seen minus unseen; closed-book recall as manipulation check; ~$15–30; side result; adds to D26, D33
- **D83** Continued-pretraining recipe · live · Qwen3.5-4B-Base + chat vector; reports 75–80%, general 20–25% (Hebrew web 8–10%, English/Python/math 4–5% each), no tool data unless dev tool calls break; 16 passes, WSD; raw ×3 seeds, synthetic ×3, general-only placebo ×1, LoRA dropped; rewrite picked on Phoenix dev reports by recall and number accuracy; freeze after chat vector + dev tool check; 3/12: the rewrites' number check changed after the full run (it dropped 44%, almost all for page layout; now 8.8%) and the corpus is cut to the raw arm's 8.41M tokens; 3/12: synthetic arm wired, smoke run 4,462 tok/s, all 7 runs ≈ $113 community A100 or ≈ $178 secure; amends D26, D79, D82
- **D84** Seen/unseen split fixed for corpus overlap · live · overlap audit: Delek shared 36% of its text with Isracard, Mor Gemel 25% with Mor Investments; Mor Gemel moves to seen, Isracard to unseen and out of the corpus; Phoenix Gamma (7%) stays unseen; every unseen report now ≤15%; closes Q21
- **D85** Planted-correction test (paper 1, secondary) · live · fixed planted lines under the cited table, all six arms on dev, 3 passes; base agent takes the planted number 29–44% on the cited page, 1% elsewhere, and still cites the real page in 172 of 175; steering on GRPO with D37's direction and an injection direction; sealed 200-question held-out slice run once in phase 8; amends D46; paper 3 still open (Q22)
- **D86** Release the filings with the dataset · live · PDFs and parsed page text ship next to the questions, credited to the issuer and Maya, with a takedown contact; annotations CC BY 4.0; no Maya terms limiting this were found; copyright of a full copy not checked, risk accepted (Liran); replaces D74
- **D87** Line between paper 2 and paper 3 · live · paper 2 trains nothing new and reports the dev/held-out exploratory rows; paper 3 = one Qwen3.5-4B base with LoRAs for text and page-image search, reranking and the agent, tested on reports published after the sealed look (FY2026, ~Mar 2027); vision pilots belong to paper 3
- **D88** Paper 2 leads with benchmark validity · amended by D91 · headline: the benchmark's labels hold up for an outside reader and it ranks systems like questions written by people (Kendall τ); trained models become supporting evidence; three human checks on held-out/dev/train only (`docs/notes/human_checks_plan.md`); built with Claude, presented as a strength; amends D80
- **D89** Paper 3 plan ("Swap the Adapter") · live · one Qwen3.5-4B base + 4 LoRAs (agent, text search, page-image search, rerank); each LoRA non-inferior (−3 pts) to a same-size specialist trained on the same data (Qwen3-Embedding-4B, Qwen3-VL-Embedding 2B/8B, Qwen3-Reranker-4B) plus paper 2's small stack; fresh test on 15 FY2026 annual reports with a 150–300 chart-page slice; serving cost of 4 models vs 2 vLLM processes vs 1 process (in-memory hidden-state patch, LoRA canary, ±1 pt parity rule); EMNLP 2027 via ARR; Yev-Decision-1 dropped to a footnote; secondary result (5/12): local question writer (Haiku vs Qwen3.5-27B vs the 4B itself), pass if CI lower end > −2 pts r@10; builds on D87
- **D90** Continued pretraining tests fixed before the runs · live · H2 = seen-minus-unseen change in F vs dose 0 (the instruct model), items averaged over 3 seeds, bootstrap over reports then seeds, seeds must agree on sign; gated by closed-book recall rising; synthetic arm judged on the interaction, covered pages primary; placebo descriptive; extra dose branches on seeds 1–2 decided now; sharpens D33, D79, D82
- **D91** Paper 2 claim: AI-written questions rank off-the-shelf systems fairly but overstate trained ones · live · amends D88; τ-b 0.79 with, 0.92 without the two trained systems (post hoc); declared B2 secondaries +5.2 (0.7 – 9.9) and +8.8 (2.2 – 13.6); MAKOR-Embed 3rd on AI-written, 9th on analyst; recommend judging trained systems on analyst, SEC and dev questions; sealed +10.8 kept as declared, beside value@10 and the +5.0 recount (`decisions/D91.md`)
