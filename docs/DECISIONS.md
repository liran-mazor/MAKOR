# Decisions

Index only: one line per decision, oldest first. Each live decision is in full in `docs/decisions/D<n>.md` (what we chose, why, and any evidence with its error bar and run ID); superseded ones are kept here as one line.
To add a decision, write `docs/decisions/D<n>.md` with the next number and add one line below; to amend one, add a dated **Amended** note to its file. Papers are cited by arXiv ID; the pre-split full text is in this file's git history.

## Setup (Sep 2026)

- **D1** Repo layout: `src/` package · live · tests import the installed package.
- **D2** Python tooling · live · uv, ruff, pytest, Python 3.12.
- **D3** Experiment tracking and logging · live · W&B; every run logs config, SHA, seed; all RL rollouts kept.
- **D4** License: Apache-2.0 · live · code only; data under TASE/MAGNA terms.
- **D5** Documentation · live · everything a reviewer must trust is versioned in the repo.
- **D6** Report charts · live (amended by D38) · cost, compute-scaling and data-scaling charts; dev only; the SFT data curve runs from the winning SFT start (2026-12-16).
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
- **D18** Lifecycle logging and the ladder chart · live · capture everything a run produces only once; entropy alarm on the on-policy arms (2026-12-15).
- **D19** RL method: GRPO with checker rewards · live · no critic; every answer checkable, so no DPO; turn cap stays 12 in RL; reward is one pass/fail grade, no format term, no −1 (2026-12-22).
- **D20** Slice tools, source kinds, how the parser is chosen · live (parser settled by D45) · search, read_page, python.
- **D21** Phase 1 split into 1 and 1b · live · slice done 2026-10-15; scale-and-freeze phase to ~15 Jan.
- **D22** Parser matching rule, set before any parser output · live · three levels: found, beside label, full cell.
- **D23** Three training arms (arXiv 2609.17848) · live · SFT only, GRPO only, SFT then GRPO. Arms redrawn by D93 (GRPO only to Q3).
- **D24** Research additions mapped to current practice · live (D24.4 amended by D38; D24.5 superseded by D26; D24.8's per-reward normalization moot by D19, 2026-12-22) · sub-items D24.1–D24.9.
- **D25** Ingestion: label pages, vision once on chart and image pages · live · offline, cached, same parse for every model.
- **D26** Continued pretraining on public Phoenix filings, seen and unseen slices · live · supersedes D24.5 and D17's corpus rule.
- **D27** SFT uses logit distillation from a same-tokenizer teacher · live · top-k KL; Qwen3.6-27B, confirmed by a dev contest vs Qwen3.5-397B (69.7% vs 57.0%, 2026-12-08); teacher data v3: 4,083 kept of 8,079 after dropping 139 refusals that followed a rejected answer (2026-12-16); dev ablations: less data costs accuracy, the citation filter and teacher odds show no gain; RL starts from SFT-main (2026-12-22).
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
- **D40** Publication plan: two papers, no third · live in part (paper 2 replaced by D65, then reframed by D88/D91; a third paper added by D87/D89) · paper 1 faithfulness; overlap rule.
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
- **D56** On-policy distillation becomes a fourth training arm for paper 1 · live · SFT then OPD, matched to SFT then GRPO; cost estimate gates it; reachability check and entropy alarm (2026-12-15).
- **D57** Sandbox outer wall: nsjail around the audit-hook child · live · 36/36 escape tests pass on a Linux VM; cannot start in Modal (gVisor) or a RunPod pod, so the RL box must be a full VM.
- **D58** Phase 3 baseline: a no-model script ties the 4B on dev · live · always-abstain scores 15/60; report answerable and unanswerable separately.
- **D59** Score answerable only; keep 25% unanswerable in test; one paragraph in paper 1 · live · amends D7, EVAL_PROTOCOL, D33 falsifier.
- **D60** Cell-edit faithfulness test: edits built for dev · live · 43/45 questions, 6 conditions; first run (24/11): cite gap +42 / +48 pts on consistent edits, closed book 0/39.
- **D61** Model pick: Qwen3.5-4B · live · k=3 on dev, +22.2pp over the 8B (CI 12.6 – 32.6pp); Gemma 4 E4B and HEBATRON checks leave the pick standing.
- **D62** Paper 1 claims: two-sided main claim, check audit, conditional mechanism · live · stick share vs SFT per arm (amended 2026-12-18; was the cite gap), Holm, no "unchanged" margin (2026-12-21); replaces D93's H1 wording and D33's falsifier.
- **D63** One eval with tagged segments (one page, two pages, unanswerable, cross_company) · live · cross_company (15 dev Qs over five filings each) is for the search paper only; phoenix_2026_Q2 relabeled phoenixgamma.
- **D64** Paper 1 runs cross_company too: multi-report harness mode · live · amends D63 and D54; one-report questions keep the round-2 prompt and tools, so earlier results stand.
- **D65** Paper 2 search-stack study (embedder × reranker); fine-tune BGE-M3 with hard negatives plus reranker distillation · method and results live; paper 2's claim replaced by D88, then D91 · 2×2 on 50 pages 0.754 → 0.844 → 0.860; MAKOR-Embed and MAKOR-Rerank beat Gemini and Cohere on held-out.
- **D66** Thinking on, capped at 512 tokens per step, Qwen's model-card sampling · live · thinking off -9.8 pts (CI -15.7 – -4.0); round-3 baseline 38.7% (CI 30.7 – 48.6).
- **D67** Paper 1's search uses the trained embedder (D65 run b) · live · dev hybrid recall@20 0.816 → 0.897; reranker reads the top 20, not 50; frozen for paper 1.
- **D68** Grader: percent vs ratio, which-company from the ranking · live · audit 46/50 agree (92.0%, CI 81.2 – 96.8%); two bugs fixed, saved runs regraded, only wrong → right flips (6–11 per 225); amends D54.
- **D69** Dev grows to 200: mix locked before writing · live · done 2026-11-25, 23 new filings; round-3 baseline macro 39.1% (CI 33.6 – 44.7).
- **D70** Search reranker: the trained 0.6B replaces the 4B for every stage · live · dev macro 39.8% vs 39.1% (paired +0.6 pts, CI -4.1 – 5.5), inside the pre-set 3-pt rule; this run is the new base-model reference.
- **D71** Test set: 25 Q3 2026 reports, ~230 questions, half seen in continued pretraining · live · random split within groups, fixed seed; amends D26.
- **D72** Paper 2 to ACL 2027 via ARR, ahead of paper 1 · venue replaced by D80 · steps (end-to-end test, sealed look, release) still hold.
- **D73** Paper 2 end-to-end test on dev: untrained vs MAKOR search stack under the same 4B agent · live · MAKOR stack +5.1 pts answer accuracy (CI 0.2 – 10.0).
- **D74** Release without report text: questions, answers, page numbers under CC BY 4.0 plus a MAYA download script · replaced by D86 · closes Q7; public filings are not free to redistribute
- **D75** Paper 2 arms frozen for the sealed test · live (amended by D77) · MAKOR-Embed seed 13, MAKOR-Rerank 06b-s0; paper 1 never uses the sealed numbers.
- **D76** Faithfulness questions: one page, two numbers, tagged `same_table` / `two_tables` · live · final set 738 (133 two_tables), frozen 2026-11-27.
- **D77** Sealed search set enlarged and sealed-run logging (amends D75) · live · search on 615, agent on 711; sealed result 28/11: search stack +10.8 r@10 (CI 7.7 – 14.1).
- **D78** Dev filings in the continued-pretraining corpus: Phoenix's only · live · other issuers' dev filings out; clarifies D26.
- **D79** Synthetic-rewrite arm for continued pretraining (exploratory, paper 1) · live · token-matched rewrites, two-sided contrasts vs raw; side result; amends D33.
- **D80** Paper 2 to the SIGIR 2027 Resource track (paper 11 Feb 2027) · live (claim amended by D88, then D91) · no ARR lottery; replaces D72's venue.
- **D81** Pairing audit of the test set; new mismatched-pair segment · live · confirmed finds move to `mismatched` (26 after expert review); test set 244; amends D71, D36.
- **D82** Dose curve for continued pretraining (exploratory, paper 1) · live · raw run scored after 0–16 passes; slope of F vs log2(passes+1), seen minus unseen.
- **D83** Continued-pretraining recipe · live · Qwen3.5-4B-Base + chat vector; reports 75–80%, general 20–25%; raw ×3, synthetic ×3, placebo ×1; peak LR 1e-5; amends D26, D79, D82.
- **D84** Seen/unseen split fixed for corpus overlap · live · Mor Gemel to seen, Isracard to unseen; every unseen report ≤15% overlap; closes Q21.
- **D85** Planted-correction test (paper 1, secondary) · live · base agent takes the planted number 29–44% on the cited page and still cites the real page; amends D46.
- **D86** Release the filings with the dataset · live · PDFs and page text ship with the questions, credited, with a takedown contact; annotations CC BY 4.0; replaces D74.
- **D87** Line between paper 2 and paper 3 · live · paper 2 trains nothing new; paper 3 = one Qwen3.5-4B base with LoRAs, tested on FY2026 reports.
- **D88** Paper 2 leads with benchmark validity · amended by D91 · three human checks on held-out/dev/train (`docs/notes/human_checks_plan.md`); amends D80.
- **D89** Paper 3 plan ("Swap the Adapter") · live · one Qwen3.5-4B base + 4 LoRAs, each non-inferior (−3 pts) to a same-size specialist; serving cost of 3 setups; parity pass (build #2); 7 training runs pre-registered 2026-12-06 (not run); writer study moved to D92.
- **D90** Continued pretraining tests fixed before the runs · live · H2 = seen-minus-unseen change in F vs dose 0, seeds must agree on sign; sharpens D33, D79, D82.
- **D91** Paper 2 claim: AI-written questions rank off-the-shelf systems fairly but overstate trained ones · live · amends D88; τ-b 0.79 with, 0.92 without the two trained systems (post hoc).
- **D92** Paper 3 secondary study: who writes the training questions (writer study, GEPA) · live, exploratory · split from D89; local writer passes if CI lower end > −2 pts r@10; writer arms dropped 2026-12-06 (budget) before any was trained.
- **D93** Paper 1 design: cause plus repair · live (numbered D57 until 2026-12-06) · SFT / SFT→GRPO / SFT→GRPO+grounding / SFT→OPD; H1 reworded by D62; GRPO only moves to Q3.
