# Related work

Papers that bear on the two research questions (D33 for paper 1, D40 for paper 2): what each did, how SLiM differs, and how much of it was actually read. Cite only papers marked **read** in either paper's related-work section; read the others in full first.

Read status: **read** = full text read; **partial** = part of the full text read; **abstract** = abstract or search snippet only.

★ = must-read (16 papers, agreed 2026-11-21): a baseline a reviewer will compare us against, or the source of a method we use. Read these in full before writing either paper; the rest are background and grow with the project.

## Citation faithfulness

| Paper | What they did | How we differ | Read |
|---|---|---|---|
| ★ Attributable Post-Rationalization in RAG Citations: A Controlled Reproduction and an RLVR Comparison (arXiv 2609.23053) | Qwen2.5-7B-Instruct vs three existing RLVR agents (Search-R1, ReSearch, R-Search); English, fixed 5-passage context, 4 datasets × ~500 questions. They plant a 4-word answer span at the end of an uncited passage and subtract a no-plant control. Base attributable rate 2.9–14.8%. Agent minus base: −1.6 to +4.3 pp; the only significant cell is R-Search on RAGTruth, +3.0 pp worse (Holm p = 0.002), gone under other variants. Powered for ~7 pp. They trained nothing, had no SFT arm, fixed plant position, and no hand audit (citing the plant may be prompt obedience). | Multi-turn tool agent over Hebrew tables; we edit the cited value instead of planting words; we train our own SFT and GRPO arms (their missing SFT arm, and the citation reward they list as future work); we add a probe, activation patching and steering. Borrow: no-plant control, difference-in-differences vs base, cluster bootstrap with Holm, a stated power target, randomized edit position, hand audit of flagged cases. | read (full v1 via a section-by-section fetch, not verbatim) |
| ★ How Do LLMs Cite? A Mechanistic Interpretation of Attribution in Retrieval-Augmented Generation (arXiv 2606.28358) | Mechanistic study of citation on Llama-3.1-8B, factoid QA; finds shallow heuristics. | Tables, Hebrew, tool use, and comparison across training stages. Closest prior for our probe and patching test (D35). | abstract |
| ★ Correctness is not Faithfulness in RAG Attributions (arXiv 2412.18004) | Reports up to 57% of correct citations are unfaithful. | Motivates the construct-validity point: a correct citation is not proof of use. | abstract |
| ClashEval: Quantifying the tug-of-war between an LLM's internal prior and external evidence (arXiv 2404.10198) | Models follow an edited context less as the edit gets less realistic. | Why our x1.6 edit is reported apart from F (D76). | abstract |
| FaithEval: Can Your Language Model Stay Faithful to Context, Even If "The Moon is Made of Marshmallows" (arXiv 2410.03727) | Tests faithfulness on unanswerable, inconsistent and counterfactual contexts. | How we score the page-only edit, where the old value survives on other pages (D76). | abstract |
| Sufficient Context: A New Lens on Retrieval Augmented Generation Systems (arXiv 2411.06037) | Small models often refuse even when the context holds the answer. | Why each arm's refusal rate sits next to the "removed" result (D76). | abstract |
| ★ The Geometry of Truth (arXiv 2310.06824, Marks & Tegmark) | Mean-difference directions for true vs false steer the model more reliably than probe weights. | Basis for building the steering direction from means (D37). | not read |
| Persona Vectors (arXiv, Anthropic, 2025) | Finds trait directions from contrasting answers and steers or monitors with them. | Same recipe, applied to "read the cited cell" (D37). | not read |
| ★ How to use and interpret activation patching (arXiv 2404.15255, Heimersheim & Nanda) | Practical guide to activation patching: clean vs corrupted runs, noising vs denoising, metric choice, and common misreadings. | Method reference for our patching test (D35); our "corrupted" run is the edited cited value. | not read |
| ★ Measuring Faithfulness in Chain-of-Thought Reasoning (arXiv 2307.13702, Anthropic) | 175B RLHF model on 8 multiple-choice tasks: truncates the CoT, adds mistakes, paraphrases it, or swaps it for filler, and scores how often the answer changes (area over the curve). Dependence on the CoT varies widely by task (0.02–0.44) and shrinks with size from 13B to 175B. No error bars, no internal check; they note an intervention rules out one failure at a time. | We edit the cited evidence, not the model's own CoT, so the right answer after the edit is known. Borrow: a no-evidence baseline beside the edit, results split by whether the model already knows the answer without the document, a hand check that edits are plausible. We add CIs and probe/patching as the internal check they lack, across SFT and GRPO. | read (figures are images; numbers from text and Table 2) |
| ★ Reasoning Models Don't Always Say What They Think (arXiv 2505.05410, Anthropic) | Paired hinted vs unhinted MMLU/GPQA questions, 6 hint types; Claude 3.7 Sonnet and R1 mention a hint they used in only 25% and 39% of cases (LLM-judged). Outcome RL on math and coding (a Claude 3.7 snapshot) lifts this early (+63% / +41% relative), then plateaus low (~28% / ~20%). In synthetic reward-hack environments the model exploits the hack on >99% of examples but says so on <2%. No CIs, closed weights, multiple-choice only; tool use, SFT/RL for faithfulness, and activation probing listed as future work. | Their score is whether the CoT mentions the hint; ours forces it by editing the cited value, in a tool-using agent on an open 4B model, with probe and patching inside the model. Our RL rewards the citation directly, so their silent-hack result is the risk we test for. Borrow: paired-flip filter, random-flip correction, faithfulness reported along the RL curve. | read |
| DisentQA: Disentangling Parametric and Contextual Knowledge with Counterfactual Question Answering (arXiv 2211.05655, Neeman, Aharoni et al., 2022) | T5-Large/XXL fine-tuned on Natural Questions with Longpre et al.'s entity substitution (every mention of the answer entity swapped in the gold passage) to give both the in-context and the memorized answer; oracle passage, one seed, no CIs. T5-11B on edited passages: 66.8 vanilla, 79.6 with counterfactual training, 85.0 adding unanswerable examples; unanswerable examples alone only 69.3, so they help only together (Table 4). Memorization is never varied; fact frequency in pretraining is left as future work (App. A). Pointed to by Roee Aharoni (30/11). | The edit is the same kind as our "consistent" cell edit, so the edit itself is not new. Ours differs: numeric table cells, isolated edits and a matched control (the cite gap), a tool-using agent that searches itself, measured across SFT/GRPO checkpoints rather than trained in, and (D79) memorization through continued pretraining as the variable. | read |
| Lost in the Middle: How Language Models Use Long Contexts (arXiv 2307.03172, Liu et al., 2023) | Multi-document QA and key-value retrieval: accuracy is highest when the relevant passage sits at the start or end of the context, and falls in the middle. Newer long-context models shrink but do not remove the effect; NoLiMa (arXiv 2502.05167) shows that retrieval collapses once the question and the evidence share no literal words. | One possible cause of our "read but lost" case (D62): the cited cell is in context but the value never reaches the answer position. We measure it per cell inside one table page and with a probe, not by passage position. Borrow: report the edited cell's position in the page and in the context as a covariate. | abstract |

## Post-training method

| Paper | What they did | How we differ | Read |
|---|---|---|---|
| ★ SFT or RL for Tool-Calling Agents? (arXiv 2609.17848) | Qwen3 0.6B–32B; SFT with LoRA best in-distribution in 15 of 18 settings. | Basis for the three training arms (D23); we measure faithfulness, not only accuracy. | abstract |
| Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs (arXiv 2312.05934) | Retrieval beats fine-tuning for injecting knowledge. | Basis for continued pretraining with retrieval (D26) and for H2. | abstract |
| ★ DeepSeekMath (arXiv 2402.03300) | Introduces GRPO: PPO without a value model, using the group of sampled answers as the baseline. | The RL algorithm of our GRPO stage; cite for the method. | not read |
| On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes (GKD, arXiv 2306.13649) | The student samples its own outputs and is trained to match the teacher's token distribution on them (reverse KL among options), fixing the train/test mismatch of plain distillation. | Method for our fourth arm (D56); we use it to test whether per-token teacher feedback keeps citations faithful where an outcome-only reward does not. | abstract |
| ★ Search-R1 (arXiv 2503.09516) | RL (PPO/GRPO) trains an LLM to interleave reasoning with search-engine calls, reward on the final answer only. | One of the agents studied in arXiv 2609.23053; the template for outcome-reward agent RL that we extend with a citation reward and a code tool. | not read |

## Synthetic continued pretraining and context reliance (D79)

| Paper | What they did | How we differ | Read |
|---|---|---|---|
| Synthetic continued pretraining (arXiv 2409.07431) | EntiGraph: rewrites a small corpus as entity-relation text; continued pretraining on it injects facts far better than raw text, and compounds with RAG. | Accuracy only; we test whether the extra memory lowers reading of the in-context page. Method source for D79's rewrites. | abstract |
| Learning Facts at Scale with Active Reading (arXiv 2508.09494) | The model writes its own study material from documents; large gains in fact recall. | No context-conflict test. | abstract |
| How Training Data Shapes the Use of Parametric and In-Context Knowledge in Language Models (arXiv 2510.02370) | Controlled synthetic-corpus pretraining varying repetition and inconsistency; confident facts win over the context. | Closest mechanism; not continued pretraining on real documents, no raw-vs-rewrite arm, no citations. | abstract |
| Context-Parametric Inversion: Why Instruction Finetuning Can Worsen Context Reliance (arXiv 2410.10796) | Context reliance rises then falls during instruction finetuning, blamed on memorized facts that clash with the context. | Instruction finetuning, not continued pretraining; data form not varied. | abstract |
| Understanding Parametric Knowledge Injection in Retrieval-Augmented Generation (arXiv 2510.12668) | LoRA document injection with RAG; the same counterfactual passage is put both in the adapter and in the prompt. | Memory never opposes the context there, so it is not evidence against D79's direction (an earlier reading had it as the opposite direction; corrected 2026-11-28). Not continued pretraining, no synthetic-vs-raw comparison. | abstract |
| Mostly Reading: What Open-Book Scores Measure in Document-Level LoRA Adapters (arXiv 2610.31017) | Per-document adapters trained on natural, rewritten and synthetic text; separates reading from recall. | Closest found; no edited context, adapters not continued pretraining, no citations. Under ARR review. | abstract |
| Believe It or Not: How Deeply do LLMs Believe Implanted Facts? (arXiv 2510.17941) | Synthetic-document finetuning implants false facts in a 70B model; beliefs survive argument but yield to tool-returned evidence. | False facts, no raw-text arm, no seen-vs-unseen comparison. | abstract |

## Continued-pretraining recipe (D83)

| Paper | What they did | How we differ | Read |
|---|---|---|---|
| Chat Vector (arXiv 2310.04799) | Adds instruct-minus-base weights to a continued-pretrained base to restore chat skills. | Our route back to chat and tool use; we check tool calls on dev after the merge. | subagent summary |
| Simple and Scalable Strategies to Continually Pre-train Large Language Models (arXiv 2403.08763) | Re-warm, re-decay and replay; ~25% replay for a large shift. | Source of the 20–25% general share. | subagent summary |
| Demystifying Domain-adaptive Post-training for Financial LLMs (arXiv 2501.04961) | Plain-text continued pretraining on an instruct model badly hurt chat. | Why we train the base model. | subagent summary |
| Data Schedules and Learning Rate Schedules Should Be Designed Together (arXiv 2610.29348) | With a decaying learning rate, target data belongs early. | Why the mix is even from step 0. | subagent summary |
| Dicta-LM 3.0 (arXiv 2602.02104); CantoneseLLM v2 (arXiv 2609.06970) | 2026 language adaptations: continued pretraining on base with replay, then chat vector or new post-training. | Same pattern, applied to one company's reports. | subagent summary |

## Dose of exposure vs reading the context (D82)

| Paper | What they did | How we differ | Read |
|---|---|---|---|
| Characterizing Mechanisms for Factual Recall in Language Models (arXiv 2310.15910) | A fact's pretraining frequency predicts whether the model ignores a counterfactual context. | Frequency in pretraining from scratch; we vary passes in continued pretraining on real reports, with an agent. | subagent summary |
| Context versus Prior Knowledge in Language Models (arXiv 2404.04633) | Entities seen more often are harder to persuade with context. | No training dose; we control the dose. | subagent summary |
| Layer of Truth: Probing Belief Shifts under Continual Pre-Training Poisoning (arXiv 2510.26829) | Varies poisoned-data dose in continued pretraining; probes internal beliefs. | Closest dose study; no edited context, no citations. | subagent summary |
| MiniCPM (arXiv 2404.06395); Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations (arXiv 2405.18392) | WSD schedule; short decays branched from the stable phase give comparable mid-run checkpoints. | Method source for D82's checkpoints. | subagent summary |

## Why a small model

| Paper | What they did | How we differ | Read |
|---|---|---|---|
| Small Language Models are the Future of Agentic AI (Belcak et al., NVIDIA, arXiv 2506.02153) | Position paper: most agent calls are repetitive and narrow, so small models suffice. Estimates a 7B model is 10–30x cheaper to serve than a 70–175B one, and that 40–70% of calls in three open-source agents could move to small models. | They argue it; we measure what a 4B agent gains and loses through each training stage, including whether it reads what it cites. Framing for both papers' intros. | abstract |

## Hebrew and financial QA

| Paper | What they did | How we differ | Read |
|---|---|---|---|
| Dicta-LM 3.0 (arXiv 2602.02104) | Hebrew LLMs and a Hebrew eval suite, with no table QA listed. | Candidate model (D14); likeliest group to publish a Hebrew financial benchmark. | abstract |
| HeQ (arXiv 2508.01812) | Hebrew reading-comprehension benchmark, about 30K pairs from Wikipedia and news. | Text, not financial tables; no citations. | abstract |
| ★ MultiFinBen (arXiv 2506.14028) | Multilingual financial benchmark, no Hebrew. | Hebrew, cell-level citations, faithfulness. | abstract |
| FinQA (arXiv 2109.00122) | English numeric QA over earnings-report text and tables, with gold reasoning programs. | Standard financial table-QA benchmark; Hebrew, a code tool instead of a program DSL, and cell-level citations. | abstract |
| TAT-QA (arXiv 2105.07624) | English QA over hybrid table + text from financial reports, many questions need arithmetic. | Same as FinQA; the closest benchmark format to ours. | abstract |
| KITAB-Bench (arXiv 2502.14949) | Arabic document OCR and parsing benchmark. | The closest right-to-left parsing work; context for the parser check (D20, D22). | abstract |

## Playbooks instead of training (paper 2, D40)

Read status from the Nov 2026 review: each paper was checked against its abstract or HTML, none read in full.

| Paper | What they did | How we differ | Read |
|---|---|---|---|
| ★ Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models (ACE, arXiv 2510.04618v3) | A generator, reflector and curator build an itemized playbook of bullets merged by code (with helpful/harmful counters and dedup), offline (train split, ≤5 epochs) or online. DeepSeek-V3.1 in every role: AppWorld 42.4 → 59.4, FiNER + Formula 69.1 → 81.9 (single runs, no CIs). Nothing under 70B (Llama-3.3-70B on FiNER: +2.4). Without labels, FiNER barely moves offline (+0.4) and drops online (−3.4). Swapping in a GPT-5.1 reflector for a DeepSeek follower adds only +0.2 over self-reflection (Table 16). Playbooks hold code, tools and domain facts. No faithfulness metric, no weight-training baseline. | ACE is our A1 baseline. We test a frontier writer for a 4B follower (A2 vs A1), where their Table 16 hints the gain may be small for a strong follower; procedure-only playbook frozen before test; Hebrew filings; against our own SFT and GRPO; citation faithfulness as well as accuracy. Borrow delta bullets, code-side merge and counters. | read (prompt figures are images, not read) |
| ★ GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning (arXiv 2507.19457v2) | Evolves a prompt as the model reflects on its own traces plus text feedback, keeping a Pareto front of candidates. On Qwen3-8B, a six-task average of 54.9 vs 48.9 for GRPO (LoRA r16, 24k rollouts, lightly tuned) and 47.8 for MIPROv2, using 1.8k–7k rollouts. Lost to GRPO on AIME-25 (32 vs 38); LiveBench gap 0.7. Single runs, no CIs. Transfer tested only weak to strong (Qwen3-8B prompts on GPT-4.1-mini: +9). v1 notes weight updates likely win when data is plentiful. | Never has a stronger model write for a weaker one (our A2), never measures faithfulness. Our A1 is close to GEPA's setting, so a reviewer will ask for GEPA with a GPT-5.5 reflection model. We add a frozen harness, Hebrew financial QA, full SFT and GRPO arms, and CIs. | read (plots and prompt dumps skimmed) |
| Optimizing Instructions and Demonstrations for Multi-Stage Language Model Programs (MIPROv2, arXiv 2406.11695) | DSPy's Bayesian search over instructions and few-shot examples together; best on 5 of 7 programs. | The older prompt-optimizer baseline. Our playbook holds procedure only: no examples, no values. | abstract |
| ★ Dynamic Cheatsheet: Test-Time Learning with Adaptive Memory (arXiv 2504.07952) | A model keeps its own memory of strategies and code across test questions. Large gains for strong models; weak ones (GPT-4o-mini) pollute it, and it can collapse. | Our playbook is built offline on practice questions and frozen before the test; the writer can be a different model from the follower. | partial |
| Agent Workflow Memory (AWM, arXiv 2409.07429) | Turns past trajectories into reusable workflows; +51.1% relative success on WebArena. | Workflows inherit the errors of the runs they came from; we keep an edit only if it helps on held-out practice questions. | partial |
| ★ SkillOpt: Executive Strategy for Self-Evolving Agent Skills (arXiv 2605.23904) | A separate optimizer model makes small edits to a skill for a frozen target, kept only on a held-out gain. Claims transfer across model sizes, without detail. | We measure that large-to-small transfer directly, on a small open model. | abstract |
| Rethinking Self-Evolving Agent Skills: Feedback Dynamics over Multiple Rounds (arXiv 2608.02636) | Over multiple rounds, 55 of 388 candidate skills set a new validation best; 9 of the 11 skills picked on validation improved on test, all from feedback that included failures. | Basis for gating every edit on held-out data and feeding the writer the follower's failures. | abstract |
| ★ On the generalization of language models from in-context learning and finetuning: a controlled study (Lampinen et al., arXiv 2505.00661) | Data-matched: in-context learning generalizes more flexibly than fine-tuning; fine-tuning on data augmented with in-context inferences catches up; the smaller model sometimes used context worse. | A reason to doubt a small follower can use a playbook; A2 vs A0 tests it on our task. | partial |

## Safety under training (D46)

Found by a search on 2026-11-19; none read in full. Venues and numbers unconfirmed until read.

| Paper | What they did | How we differ | Read |
|---|---|---|---|
| LLMs Encode Harmfulness and Refusal Separately (arXiv) | Many jailbreaks switch off refusal while the model still represents the request as harmful; a probe on the harm signal matched Llama Guard 3 8B. | We test whether RL tool-use training pulls the two apart, on matched SFT and GRPO checkpoints. | abstract |
| Refusal in Language Models Is Mediated by a Single Direction (arXiv) | Refusal is carried by one direction; removing it removes refusals, adding it adds them. | Basis for the refusal direction we steer with. | abstract |
| Programming Refusal with Conditional Activation Steering (arXiv) | Adds the refusal direction only when a probe says the request is harmful. | We measure what it costs a trained agent's main task. | abstract |
| Improving Alignment and Robustness with Circuit Breakers (arXiv) | Trains the model so harmful internal states are scrambled. | The trained-in alternative to steering; not tested here. | abstract |
| Agentic Reinforcement Learning for Search Misaligns Instruction-Tuning | Search-agent RL (PPO and GRPO) cut refusals in Qwen and Llama. | The behaviour we look inside; we add probes, a citation reward and a repair. | abstract |
| Constitutional Classifiers++: Efficient Production-Grade Defenses against Universal Jailbreaks (arXiv) | Cheap probes screen all traffic and escalate suspicious exchanges. | Why inside-the-model monitors matter in production. | abstract |
| The Attacker Moves Second: Stronger Adaptive Attacks Bypass Defenses Against LLM Jailbreaks and Prompt Injections (arXiv) | Adaptive attacks broke 12 published defenses. | Why we claim nothing about robustness to attackers. | abstract |
