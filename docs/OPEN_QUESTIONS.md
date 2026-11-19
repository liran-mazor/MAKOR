# Open questions

Questions that are not decided yet. When one is answered, it moves to `DECISIONS.md` as a numbered entry and is deleted here.

| # | Question | Blocks | Raised |
|---|---|---|---|
| Q1 | What margin counts as "less faithful" for H1 and H2, and how many questions does the faithfulness set need (D36)? Set from a power calculation (EVAL_PROTOCOL) before the test set is frozen. | Test freeze, ~15 Jan | 2026-11-03 (D33) |
| Q2 | How many seeds per trained stage? Reviewers expect 2 or more; each one costs a run. | Phase 5 budget | 2026-11-01 |
| Q3 | Which stages and extras are cut to fit the ~10 Apr deadline (D29)? Candidates: scaling-curve runs, the DictaLM arm, the quantization grid, the small model's thinking-budget sweep, on-policy distillation. (GPT-5.5's sweep and pass^k are already dropped, D38.) | Phase 6 plan | 2026-11-01 |
| Q4 | How do we separate "the citation followed the edit" from "the answer followed the edit"? Start from arXiv 2609.23053's control. | Faithfulness test design | 2026-11-03 (D33) |
| Q5 | Do both workshops' calls allow an arXiv preprint while a paper is under review, and what do they say about overlap with another submission? Paper 1's long version goes on arXiv a few days before paper 2 is submitted (D40); so far only ARR's call has been read (2026-11-16). | Submission of both papers | 2026-11-01; reworded 2026-11-16 (D40) |
| Q7 | Does TASE allow publishing questions, answers and cell references from the filings? The 2026-10-20 reply covers downloading only (D32). | Benchmark release | 2026-11-03 (D32) |
| Q8 | Which ACL 2027 workshop for each paper? The accepted-workshop list is not out yet; FinNLP for paper 1 if it runs there (D29). Paper 2's fallback is an EMNLP 2027 workshop (D40). | Submission | 2026-11-01 |
| Q9 | Is MAKOR free on GitHub? Web and Hugging Face are clear (D34). | Release | 2026-11-03 |
| Q10 | Which retrieval for `search_report`: BM25, BGE-M3 or a hybrid? Picked by hit rate on the dev set (did the gold page come back). | Phase 2 search tool | 2026-10-01 |
| Q11 | What makes paper 2's arms "solid" by the ~10 Apr freeze? Write the bar before the arms run. If they miss it and paper 2 moves to an EMNLP 2027 workshop, which sealed set measures them, since the test and faithfulness sets are opened only once (D36)? | Phase 3b start | 2026-11-16 (D40) |
| Q12 | Does the D27 open teacher also write a playbook, as an arm beside GPT-5.5's (A2)? Open weights and no API spend; it would show whether the gain needs a frontier writer. | Phase 3b start | 2026-11-16 (D40) |
| Q13 | What margins count as "training's accuracy" and "no cost to faithfulness" for paper 2? A claim of no difference needs its margin fixed in advance, from the same power calculation as Q1, and it may need more test questions. | Test freeze, ~15 Jan | 2026-11-16 (D40) |
| Q14 | For the safety check (D46): English public harm sets only, or add a small Hebrew slice? And what drop in refusals counts as "weakened"? Fixed before the checkpoints are tested. | Phase 6b | 2026-11-19 (D46) |
