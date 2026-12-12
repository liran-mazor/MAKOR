# Related work

Papers that bear on the three papers (D33 for paper 1, D91 for paper 2, D89 for paper 3): what each did, how MAKOR differs, and how much of it was actually read. Cite only papers marked **read** in either paper's related-work section; read the others in full first.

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
| HEBATRON (arXiv 2605.11255) | PwC Next + MAFAT: Nemotron-3-Nano 30B MoE (~3B active) with ~154B tokens of Hebrew continued pretraining and 2M SFT samples, Apache-2.0 weights; Hebrew avg 73.8 vs Gemma-3-27B 76.3; English drops after CPT despite a "no forgetting" claim. | General Hebrew chat, no finance, tool use, retrieval or faithfulness; untested here, so a reviewer may ask for it as a baseline (paper 1) and why the one base is not it (paper 3). | abstract + first half |
| HEntailment (arXiv 2611.37176) | Bar-Ilan, EACL 2027: native Hebrew NLI built from existing QA/summary data; contradictions by swapping numbers or entities; training on translated NLI hurts native items. | Their number swaps are text-level labels, ours edit the cited cell and check the answer; supports native over translated Hebrew eval (paper 2, D88). | abstract + first half |

## Abstention and the always-abstain baseline (D58, D59)

From the novelty check of 2026-11-21 (verdict: not novel; a reporting duty, not a finding). Read depth was not recorded per paper.

| Paper | What they did | How we differ | Read |
|---|---|---|---|
| Know What You Don't Know: Unanswerable Questions for SQuAD (arXiv 1806.03822) | ~50% unanswerable dev/test; an always-abstain baseline gets 48.9 test F1, and models sit closer to it than to humans. | The same point, seven years earlier, on extractive QA; we cite it for D59's split reporting. | not recorded |
| TrustSQL: A Reliability Benchmark for Text-to-SQL Models with Diverse Unanswerable Questions (arXiv 2403.15879) | An Abstain-All baseline; under a penalty for wrong answers no method beats it. | Strongest prior art (LLM-era, table-adjacent); ours is small tool-using agents on Hebrew filings. | not recorded |
| Knowing When Not to Answer: Evaluating Abstention in Multimodal Reasoning Systems (arXiv 2604.14799) | Always-, never- and random-abstain anchors; answerable and unanswerable accuracy reported apart. | Multi-agent, not tool-using, not finance. | not recorded |
| AbstentionBench: Reasoning LLMs Fail on Unanswerable Questions (arXiv 2506.09038) | Abstention recall/precision/F1; reasoning fine-tuning lowers abstention ~24%. | No trivial baseline; the drift direction under training is why D59 splits gains. | not recorded |
| GRACE: Reinforcement Learning for Grounded Response and Abstention under Contextual Evidence (arXiv 2601.04525) | RL for abstention on QASPER/HotpotQA (Qwen3-4B, Llama3.1-8B); per-split and balanced accuracy. | English, no tables or finance; D33 rejected abstention as a research question because of it. | not recorded |
| DeclineCraft: A RAG Abstention Benchmark (arXiv 2610.28340) | 700 answerable / 300 unanswerable; per-split rates plus a balanced F1. | Minecraft wiki domain. | not recorded |
| When2Call (arXiv 2504.18851) | Tool-calling abstention (call / ask / refuse), macro F1 because accuracy hides never-refuse models. | Closest agent/tool work; no trivial baseline. | not recorded |
| Unanswerability Evaluation for Retrieval Augmented Generation (arXiv 2412.12300) | UAEval4RAG: unanswered and acceptable ratios plus a joint score. | Metric source for the sealed agent test (D77). | not recorded |
| RealFin (arXiv 2602.07096) | Finance questions with premises removed; models guess. | No trivial baseline mentioned. | abstract |
| Know Your Limits: A Survey of Abstention in Large Language Models (arXiv 2407.18418) | Surveys abstention metrics (accuracy/precision/recall/F1, coverage, effective reliability, AURC). | Does not raise the trivial-baseline issue. | not recorded |
| Rejection Improves Reliability (arXiv 2403.18349) | RL from knowledge feedback to refuse unknown questions. | Definitions not re-read. | not recorded |
| Why Language Models Hallucinate (arXiv 2509.04664) | Under 0-1 grading guessing is optimal; benchmarks should penalise confident errors more than abstentions. | Our set has the mirror problem (abstention is sometimes correct and cheap); one sentence in paper 1. | not recorded |

TAT-QA (arXiv 2105.07624), T2-RAGBench (arXiv 2506.12071) and FinanceBench have no unanswerable items, so the issue never arises there.

## Evaluation statistics and metrics (paper 2 sealed run, D77)

Sources behind D77's metric rules (research note of 2026-11-27, before the look). Read depth was not recorded.

| Paper | What we take |
|---|---|
| τ-bench (arXiv 2406.12045); Beyond pass@1: A Reliability Science Framework for Long-Horizon LLM Agents (arXiv 2603.29231) | pass^k next to pass@k and mean@k |
| Enabling Large Language Models to Generate Text with Citations (ALCE, arXiv 2305.14627) | citation precision vs recall |
| Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations (arXiv 2411.00640) | clustered bootstrap, effect size with CI as the headline, seed spread |
| Towards Reliable Testing for Multiple Information Retrieval System Comparisons (arXiv 2501.03930) | Holm on headline contrasts, BH across the exploratory table |
| Bowyer, Aitchison, Ivanova, small-data critique of CLT error bars (arXiv 2503.01747) | "not shown on this set", never "no difference" |
| Moving Beyond Downstream Task Accuracy for Information Retrieval Benchmarking (arXiv 2212.01340) | latency p50/p95, cost per 1K queries, index size |
| RefusalBench (arXiv 2510.10390); Measuring and Enhancing Trustworthiness of LLMs in RAG (arXiv 2409.11242) | over-refusal rate; joint answerable/unanswerable score |
| eRAG (arXiv 2404.13781); RAGChecker (arXiv 2408.08067) | accuracy conditioned on gold shown; context utilization |
| AI Agents That Matter (arXiv 2407.01502) | tokens, turns, searches and cost per correct answer |

Playbooks instead of training (D40's paper 2, replaced by D65): the review table is in commit 7948719.

## AI-written vs real questions (paper 2, D88)

| Paper | What they did | How we differ | Read |
|---|---|---|---|
| Synthetic Test Collections for Retrieval Evaluation (arXiv 2405.07767) | LLM-generated queries and judgments for TREC passage ranking; system rankings agree with real queries, Kendall τ 0.82 – 0.86. Follow-up on bias: arXiv 2506.10301. | Hebrew financial reports, page-level; analyst questions adapted to the same reports; our τ-b 0.79 (292 questions, pre-declared B2); we also test whether retrievers trained on AI-written questions keep their gain. | abstract |
| Beyond Benchmark Scores: How Synthetic and Authentic Query Distributions Diverge in RAG Evaluation (arXiv 2609.14579) | University RAG case study: the best configuration on synthetic queries was the worst on real ones. No fine-tuning. | We compare ~16 systems and add the train-on-AI-questions transfer test. | abstract |
| When Synthetic Data Hurts: On Catastrophic Forgetting in Skill Retrieval for LLM Agents (arXiv 2609.10750) | Retriever fine-tuned on synthetic data improves in distribution and drops on real / out-of-distribution queries; skill retrieval. | Closest to our transfer test; we test it on paired AI-written and analyst questions over the same financial reports. Numbers to verify before citing. | abstract |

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

## One base, many jobs (paper 3, D89)

Found by a search on 2026-12-03; each paper checked against its arXiv abstract (a few against the HTML), none read in full. No Hebrew visual-document retrieval benchmark or trained Hebrew page-image retriever was found: ViDoRe V3, VisR-Bench and MIRACL-VISION all leave Hebrew out.

| Paper | What they did | How we differ | Read |
|---|---|---|---|
| ★ Hydra: Unifying Document Retrieval and Generation in a Single Vision-Language Model (arXiv 2603.28554) | One retrieval LoRA on Qwen3.5-4B, toggled at inference: on gives ColBERT-style page embeddings, off gives the untouched base generator. Peak memory 28.85 → 10.77 GB vs two co-resident models; GritLM-style joint training broke LoRA-on generation. Single author. | Closest prior work, same base model. Hydra has one adapter and two jobs; we have four (agent, text embedder, page-image embedder, reranker), each tested for non-inferiority against a size-matched specialist trained on the same data, in Hebrew. | abstract |
| SV-RAG: LoRA-Contextualizing Adaptation of MLLMs for Long Document Understanding (arXiv 2411.01106) | Two adapters on one multimodal LLM: one retrieves evidence pages, one answers. | Same pattern earlier; no reranker, no text embedder, no specialist baselines, no serving cost study. | abstract |
| Generative Representational Instruction Tuning (GritLM, arXiv 2402.09906) | One model full-tuned to embed and generate, told which by the instruction; speeds RAG by reusing one model. | Full fine-tuning of one shared model; we freeze the base and add one LoRA per job, so the agent's weights never move. | abstract |
| OneGen: Efficient One-Pass Unified Generation and Retrieval for LLMs (arXiv 2409.05152) | Special retrieval tokens let one forward pass both generate and retrieve. | Text only, one model trained jointly; we keep jobs in separate adapters. | abstract |
| One Model Is Enough: Native Retrieval Embeddings from LLM Agent Hidden States (arXiv 2603.08429) | A projection head maps the agent's hidden states to the embedder's space; keeps 97% of generate-then-encode retrieval on QReCC. | Source for our one-process option (embeddings from last-token states of a generate run). English conversational search, text only, no reranker. | abstract |
| GRC: Unifying Reasoning-Driven Generation, Retrieval and Compression (arXiv 2605.09100) | Meta latent tokens let one model generate, embed and compress context in one forward pass. | One jointly trained model; no page images, no reranking, no size-matched specialist comparison. | abstract |
| A Unified Model and Document Representation for On-Device Retrieval-Augmented Generation (arXiv 2604.14403) | The same document representation serves retrieval and compressed context; matches a standard RAG reader with ~1/10 of the context. | Shared representation, not shared base with per-job adapters; on-device memory, not server cost. | abstract |
| LLM2Vec: Large Language Models Are Secretly Powerful Text Encoders (arXiv 2404.05961) | Turns a decoder LLM into an embedder with bidirectional attention, masked next-token prediction and contrastive training. | Converts the whole model into an encoder; ours must stay a generator with the embedder in a LoRA. | abstract |
| E2Rank: Unifying Text Embedding and Listwise Reranking for Effective and Efficient Search (arXiv 2510.22733) | One embedding model also reranks: the listwise prompt becomes a query scored by cosine against stored document embeddings. | Embedding plus reranking without generation; our reranker is a separate yes/no LoRA on the agent's base. | abstract |
| Activated LoRA: Fine-tuned LLMs for Intrinsics (arXiv 2504.12397); Efficient Multi-Adapter LLM Serving via Cross-Model KV-Cache Reuse with Activated LoRA (arXiv 2512.17910) | aLoRA adapts only tokens after it is invoked, so it reuses the base model's KV cache; the follow-up builds this into vLLM, up to 58x lower end-to-end latency in multi-adapter pipelines. | Candidate serving trick for switching from agent to reranker on the same context; we report whether it beats plain multi-LoRA serving on our traffic. | abstract |
| jina-embeddings-v3: Multilingual Embeddings With Task LoRA (arXiv 2409.10173); jina-embeddings-v4: Universal Embeddings for Multimodal Multilingual Retrieval (arXiv 2506.18902); jina-embeddings-v5-text: Task-Targeted Embedding Distillation (arXiv 2602.15547) | One embedding base with a LoRA per task (retrieval, similarity, classification, and in v4 text and page images). | Task LoRAs inside one embedder; ours span embedder, reranker and a tool-using generator on one base. | abstract |
| ★ ColPali: Efficient Document Retrieval with Vision Language Models (arXiv 2407.01449) | Page images embedded by a VLM as multi-vectors, scored by late interaction; introduces ViDoRe. | The page-image retrieval method family; we train it for Hebrew pages. | abstract |
| Unifying Multimodal Retrieval via Document Screenshot Embedding (DSE, arXiv 2406.11251) | One vector per page screenshot from a VLM, no parsing. | The single-vector alternative to ColPali; which one our page LoRA uses must be stated and justified. | abstract |
| ViDoRe V3: A Comprehensive Evaluation of Retrieval Augmented Generation in Complex Real-World Scenarios (arXiv 2601.08620) | 26K enterprise pages, 3,099 human-checked queries in 6 languages; documents English and French. | No Hebrew; our fresh FY2026 test with a chart and scan slice is the Hebrew counterpart. | partial (HTML, languages only) |
| ★ Qwen3-VL-Embedding and Qwen3-VL-Reranker: A Unified Framework for State-of-the-Art Multimodal Retrieval and Ranking (arXiv 2601.04720) | Multimodal embedders and rerankers built on Qwen3-VL, text and document images in one space. | Our page-image specialist baselines (2B and 8B), retrained on our data. | abstract |
| ★ Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models (arXiv 2506.05176) | Text embedders and rerankers on Qwen3; the reranker scores relevance from the yes/no token logits. | Our text-embedder and reranker specialists (4B), retrained on our data; our reranker LoRA uses the same yes/no scoring. | abstract |
| Nemotron ColEmbed V2: Top-Performing Late Interaction Embedding Models for Visual Document Retrieval (arXiv 2602.03992) | Late-interaction page retrievers that top ViDoRe. | Our strongest off-the-shelf page-image row (19.9% r@10 on Hebrew held-out vs 61.5% for our pilot LoRA). | abstract |
| MIRACL-VISION: A Large, multilingual, visual document retrieval benchmark (arXiv 2505.11651); VisR-Bench: An Empirical Study on Visual Retrieval-Augmented Generation for Multilingual Long Document Understanding (arXiv 2508.07493) | Multilingual page-image retrieval benchmarks (18 and 16 languages); image retrievers lag text retrievers across languages, and Arabic, the only right-to-left language in VisR-Bench, is among the hardest. | Neither covers Hebrew (VisR-Bench checked in the HTML; MIRACL-VISION inferred from MIRACL's language list, unverified). | abstract |
| KoViDoRe: A Benchmark for Korean Visual Document Retrieval (arXiv 2608.20840) | Korean page-retrieval benchmark plus a public training set; current models struggle on Korean structured pages. | The template for a single-language resource; ours is Hebrew, right-to-left, financial, with a trained retriever. | abstract |
| Retrieval or Representation? Reassessing Benchmark Gaps in Multilingual and Visually Rich RAG (arXiv 2603.04238) | With better transcription, BM25 recovers much of the gap to multimodal retrievers. | A reviewer will ask for BM25 over our parsed text beside the page-image LoRA; paper 2's text stack covers it. | abstract |
| Efficient Iterative Retrieval with Heterogeneous Batching (Orthrus) (arXiv 2609.25405), EMNLP 2026 | Mistral-7B generation and an e5-mistral embedding LoRA batched in one vLLM engine; chunked embedding and per-type token-weighted queues against embeds waiting behind generation; up to 55.8% lower p99 on iterative RAG. | Closest to paper 3's one engine: it already shows embed + generate in one engine and the waiting problem. Ours adds a page-image embedder, a reranker and an agent, size-matched specialists, an agentic trace and cost per card; their scheduler is the fix to test on our trace. | full text (via subagent) |
| S-LoRA: Serving Thousands of Concurrent LoRA Adapters (arXiv 2311.03285); Punica: Multi-Tenant LoRA Serving (arXiv 2310.18547) | Batch many LoRAs over one base on the GPU with custom kernels and paged adapter memory. | The serving basis for "one base is cheaper"; we measure four jobs of one pipeline, not many tenants. | abstract |
| dLoRA: Dynamically Orchestrating Requests and Adapters for LoRA LLM Serving (OSDI 2024, not on arXiv) | Merges and unmerges adapters per replica and migrates requests and adapters across replicas. | Same, cluster-level; our cost claim is single-GPU. | abstract (USENIX page) |
| InfiniLoRA: Disaggregated Multi-LoRA Serving for Large Language Models (arXiv 2604.07173); Loquetier: A Virtualized Multi-LoRA Framework for Unified LLM Fine-tuning and Serving (arXiv 2511.00101) | Newer multi-LoRA systems: LoRA execution split from the base model; fine-tuning and serving in one runtime. | Context for the serving section; we use stock vLLM. | abstract |
| Beveridge: Open Weight System One Decision Models with Calibrated Probabilities (arXiv 2611.18655) | Decision models answer typed yes/no or choice questions in one forward pass with calibrated probabilities; a 0.4B model beats general LLMs on their benchmark. | Basis for treating reranking as a calibrated yes/no decision; we compare against a Qwen3.5-4B decision model zero-shot. | abstract |
| To Jev or Not to Jev: When Can System-1 Decision Models Replace LLM Judges? (arXiv 2611.00505); General Decision Models: Benchmarking and Insights Beyond Jev (arXiv 2610.03935) | Decision models match some generative judges and are strong when evidence is in the input, but overstate their probabilities. | Why Yev-Decision-1 (a Qwen3.5-4B decision model on Hugging Face, model card only, no paper) is a zero-shot reranker row, with calibration reported. | abstract |
| Certifying Compressed Language Models: An Audit and a Statistical Toolkit (arXiv 2608.15046) | Per-item churn runs ~5x the net accuracy delta; of 16 audited equivalence claims, none states a margin in advance or releases matching per-item outputs. | No standard non-inferiority reference for ML evals was found; this is the closest. We state the −3 point margin before the test and release per-item outputs. | abstract |
| MORE (arXiv 2607.02956) | Multilingual document parsing benchmark; Hebrew is a sliver of a 5% "Other" bucket. | Parsing, not retrieval. | abstract |
| DictaRashi (arXiv 2611.29760); NeoDictaBERT (arXiv 2510.20386) | Hebrew base resources; NeoDictaBERT includes a Hebrew Semantic Retrieval benchmark (text). | None is visual retrieval. | abstract |

**Hebrew page-image retrieval novelty check (2026-12-03, arXiv API, web and HF Hub search).** Gap for Hebrew, partial for RTL scripts: no Hebrew page-image retrieval benchmark, model or evaluation found (high confidence; medium that nothing is in press). "Visual retrievers fail on non-Latin scripts" is already known (MIRACL-VISION, VisR-Bench), so Hebrew is a new data point, not the discovery. Possibly novel: hub collapse (a few pages win most queries) as the failure mode of visual retrievers on a low-resource script; worth a k-occurrence skew measure and a check on Arabic/Farsi MIRACL-VISION. A reviewer will ask for an OCR/parse-quality control with BM25 on the same text (arXiv 2603.04238) and a fine-tuned visual retriever on the same Hebrew pairs before any modality claim (answered by the D89 pilots, `docs/notes/vision_pilot_plan.md`).
