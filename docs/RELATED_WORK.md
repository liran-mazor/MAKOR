# Related work

Papers that bear on the two research questions (D33 for paper 1, D40 for paper 2): what each did, how SLiM differs, and how much of it was actually read. Cite only papers marked **read** in either paper's related-work section; read the others in full first.

Read status: **read** = full text read; **partial** = part of the full text read; **abstract** = abstract or search snippet only.

## Citation faithfulness

| Paper | What they did | How we differ | Read |
|---|---|---|---|
| Attributable Post-Rationalization in RAG Citations: A Controlled Reproduction and an RLVR Comparison (arXiv 2609.23053) | Qwen2.5-7B and three existing RL search agents (Search-R1, ReSearch, R-Search); English, single-turn, five fixed passages; planting probe with a no-planting control. RL changed the attributable rate by at most ±4 points, mostly not significant. They trained nothing. | Multi-turn agents with tools; Hebrew tables; we edit the cited value instead of planting words; we train every stage ourselves, including GRPO with a citation reward, which they list as future work. Borrow their control. | partial (~59% verbatim, rest from a summary) |
| How Do LLMs Cite? A Mechanistic Interpretation of Attribution in Retrieval-Augmented Generation (arXiv 2606.28358) | Mechanistic study of citation on Llama-3.1-8B, factoid QA; finds shallow heuristics. | Tables, Hebrew, tool use, and comparison across training stages. Closest prior for our probe and patching test (D35). | abstract |
| Correctness is not Faithfulness in RAG Attributions (arXiv 2412.18004) | Reports up to 57% of correct citations are unfaithful. | Motivates the construct-validity point: a correct citation is not proof of use. | abstract |
| Wallat et al. (2025), the planting probe used by arXiv 2609.23053 | Origin of the planting probe. | Find and read before citing. | not read |
| The Geometry of Truth (arXiv, Marks & Tegmark) | Mean-difference directions for true vs false steer the model more reliably than probe weights. | Basis for building the steering direction from means (D37). | not read |
| Persona Vectors (arXiv, Anthropic, 2025) | Finds trait directions from contrasting answers and steers or monitors with them. | Same recipe, applied to "read the cited cell" (D37). | not read |

## Post-training method

| Paper | What they did | How we differ | Read |
|---|---|---|---|
| SFT or RL for Tool-Calling Agents? (arXiv 2609.17848) | Qwen3 0.6B–32B; SFT with LoRA best in-distribution in 15 of 18 settings. | Basis for the three training arms (D23); we measure faithfulness, not only accuracy. | abstract |
| Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs (arXiv 2312.05934) | Retrieval beats fine-tuning for injecting knowledge. | Basis for continued pretraining with retrieval (D26) and for H2. | abstract |
| GRACE (arXiv 2601.04525) | Abstention in English retrieval QA. | Rejected as our main question (D33); related to unanswerable questions. | abstract |

## Hebrew and financial QA

| Paper | What they did | How we differ | Read |
|---|---|---|---|
| Dicta-LM 3.0 (arXiv 2602.02104) | Hebrew LLMs and a Hebrew eval suite, with no table QA listed. | Candidate model (D14); likeliest group to publish a Hebrew financial benchmark. | abstract |
| HeQ (arXiv 2508.01812) | Hebrew reading-comprehension benchmark, about 30K pairs from Wikipedia and news. | Text, not financial tables; no citations. | abstract |
| ParaShoot (arXiv 2109.11314) | Hebrew SQuAD-style QA, about 3K examples. | Same as HeQ. | abstract |
| MultiFinBen (arXiv 2506.14028) | Multilingual financial benchmark, no Hebrew. | Hebrew, cell-level citations, faithfulness. | abstract |
| KITAB-Bench (arXiv 2502.14949) | Arabic document OCR and parsing benchmark. | The closest right-to-left parsing work; context for the parser check (D20, D22). | abstract |

## Playbooks instead of training (paper 2, D40)

Read status from the Nov 2026 review: each paper was checked against its abstract or HTML, none read in full.

| Paper | What they did | How we differ | Read |
|---|---|---|---|
| Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models (ACE, arXiv 2510.04618) | A generator, reflector and curator build an itemized playbook from traces; edits are small bullets merged by code, not full rewrites. DeepSeek-V3.1 in every role: AppWorld 42.4 → 59.4, finance (FiNER + Formula) 69.1 → 81.9. Weaker without reliable feedback or a strong reflector. | One model writes and follows there; we separate a frontier writer from a small follower (A1 vs A2), on Hebrew filings, and check faithfulness, not only accuracy. Closest to our loop. | partial |
| GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning (arXiv 2507.19457) | Evolves a prompt by reflecting on traces and keeps a Pareto front of candidates. On Qwen3-8B, a six-task average of 54.9 vs 48.9 for GRPO (24k rollouts); lost to GRPO on AIME-25. Transfer tested only small to large (a Qwen3-8B prompt helped GPT-4.1-mini). | We test a large writer for a small follower, against our own SFT and GRPO on the same test, and on faithfulness. | partial |
| Optimizing Instructions and Demonstrations for Multi-Stage Language Model Programs (MIPROv2, arXiv 2406.11695) | DSPy's Bayesian search over instructions and few-shot examples together; best on 5 of 7 programs. | The older prompt-optimizer baseline. Our playbook holds procedure only: no examples, no values. | abstract |
| Dynamic Cheatsheet: Test-Time Learning with Adaptive Memory (arXiv 2504.07952) | A model keeps its own memory of strategies and code across test questions. Large gains for strong models; weak ones (GPT-4o-mini) pollute it, and it can collapse. | Our playbook is built offline on practice questions and frozen before the test; the writer can be a different model from the follower. | partial |
| Agent Workflow Memory (AWM, arXiv 2409.07429) | Turns past trajectories into reusable workflows; +51.1% relative success on WebArena. | Workflows inherit the errors of the runs they came from; we keep an edit only if it helps on held-out practice questions. | partial |
| SkillOpt: Executive Strategy for Self-Evolving Agent Skills (arXiv 2605.23904) | A separate optimizer model makes small edits to a skill for a frozen target, kept only on a held-out gain. Claims transfer across model sizes, without detail. | We measure that large-to-small transfer directly, on a small open model. | abstract |
| Rethinking Self-Evolving Agent Skills: Feedback Dynamics over Multiple Rounds (arXiv 2608.02636) | Over multiple rounds, 55 of 388 candidate skills set a new validation best; 9 of the 11 skills picked on validation improved on test, all from feedback that included failures. | Basis for gating every edit on held-out data and feeding the writer the follower's failures. | abstract |
| On the generalization of language models from in-context learning and finetuning: a controlled study (Lampinen et al., arXiv 2505.00661) | Data-matched: in-context learning generalizes more flexibly than fine-tuning; fine-tuning on data augmented with in-context inferences catches up; the smaller model sometimes used context worse. | A reason to doubt a small follower can use a playbook; A2 vs A0 tests it on our task. | partial |
| Learning by Distilling Context (arXiv 2209.15189) | Training a model to act as if a context were in its prompt beat plain gradient descent by 9% on SPIDER. | How a playbook worth keeping would move into the weights; not part of paper 2's claim. | abstract |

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
