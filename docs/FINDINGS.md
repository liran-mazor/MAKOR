# Findings

Stories behind the numbers, found along the way: things that surprised us or show what the model does. Each entry has a date, the number, what it means, and the decision note or run it comes from. Newest first. These answer "what did you find out along the way?"

## 2026-11-26 · Better search helps the agent stop, not stop guessing (D73)
With the same untrained agent, MAKOR search raises right answers by 5.1 pts on dev (38.0% → 43.1%, CI 0.2 – 10.0). On the 50 questions whose answer is not in the report, it also says "not in the report" more often: 43 of 150 tries vs 29 (+9.3 pts, CI 0.7 – 18.7). The agent almost never guesses a number there (2 and 5 tries). Without an answer to find, it usually keeps searching until the turn limit and gives no answer (105 vs 116 tries). Better search lets it decide sooner that the number is not there. It is not giving up more in general: on answerable questions it wrongly says "missing" in under 1% of tries in both arms. So the agent's failure on missing answers is mostly running out of turns, not making things up. Runs `r2-20261126-0905-9adb8db-qwen-all-samp-b512-base-none` and `…-r3-06b-s0`, W&B makor-harness c46d7ab5d059 / ca5b75c4446a.

## 2026-11-25 · More questions still help the embedder, but each doubling helps less (D65 step 10)
Training the BGE-M3 embedder on 25%, 50% and 100% of the questions (three seeds each) gives 90.3%, 92.9% and 93.9% held-out top-20 recall. The second doubling adds 1.0 pts (CI 0.2 – 1.9), well under the 2.6 pts of the first (CI 1.8 – 3.6). Once the embedder is fused with BM25, as it is used in practice, the last doubling disappears: +0.7 pts top-10 (CI −0.4 – 1.7). So the embedder is near its data ceiling for this recipe, and keyword search covers most of what extra questions would add. The reranker looked the same in step 9: more data is no longer the lever at this size. W&B 957dc9a197ed.

## 2026-11-25 · Aiming new questions at the reranker's misses buys nothing (D65 step 9)
Adding 356 questions written to target the reranker's misses scores the same as adding 356 random ones, on the 0.6B reranker over three seeds each: 85.3% vs 85.5% top-10 on the trained embedder's top 20 (gap −0.2 pts, CI −0.9 – 0.5). Neither beats training on the original questions alone (85.0%; +0.3 and +0.5 pts, both CIs span zero), and every other 2×2 cell lands within ±0.3. So at this size, a few hundred more questions barely move the reranker, however they are chosen: it looks data-saturated, and error-driven data selection does not beat random. The caveat is that the misses came from the 4B fold models, not the 0.6B. Run tag `20261125-1502-de44580-arms`, W&B a6e3a4be333b.

## 2026-11-25 · Right answers, wrong pages (D69)
On the 200-question dev set, the base model gets 42.4% of answerable questions right, but only 18.2% right **and** citing the page the number is printed on. More than half of its right answers cite a different page, before any training. This is the paper's question ("Cited but Not Read") showing up in the base model. Next: read a sample of right-but-uncited runs and see where each number came from. Run `r2-20261125-0153-de44580-qwen-runpod-b512`.

## 2026-11-25 · It rarely says "not in the report" (D69)
On the 50 unanswerable questions it says the answer is missing only 22.0% of the time (CI 14.5 – 30.4). *Corrected 2026-11-26:* the rest are not guesses. In 113 of the 150 tries it keeps searching until the turn limit and ends with no answer; it gives a number in only 4. The cell-edit test points the same way: when the cell is removed, it abstains in 4 of 39 runs. Same run.

## 2026-11-25 · Five companies are easier than two pages (D69)
Cross-company questions (five filings) score 51.4%, two-page questions in one filing 35.6%. That is the opposite of the expected order. Unexplained so far; one guess is that cross-company cells sit in headline tables that are easy to find. Same run.

## 2026-11-24 · The edited cell was found on another page (D60)
With only the gold page edited, the model often answers with the original value, read from another page that prints the same number (9 runs keep the old value, vs 2 when every copy is edited). So "kept the old value" is not by itself unfaithful: filings repeat numbers, and a faithfulness test has to edit every copy. Closed book it gets 0 of 39 right, so memory is not supplying the numbers. Run `r2-20261124-1903-0bc55b3-qwen-runpod-b512+celledit`.
