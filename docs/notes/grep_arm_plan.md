# Grep-only arm (paper 2, exploratory) — plan, set before the run

2026-12-03 · dev only · exploratory (not a D75 frozen arm, never run on the sealed set without a new note)

**Question:** how much of the agent's accuracy comes from the search stack at all? Agents in the wild (coding agents, many RAG demos) search with plain text matching. If the same 4B agent with grep does about as well as with MAKOR's stack, the stack's +5 pts (D73) is the wrong story; if grep falls well below the untrained stack, it shows how much dense + rerank buys before any training.

## Identical to the D73 dev arms

- Agent: Qwen3.5-4B untrained, thinking capped at 512 tokens (`b512`, D66), model-card sampling, k = 3 samples per question.
- Questions: all 200 dev questions (165 single-filing + 35 cross-company, `--segment all`).
- Limits: top 5 results per search (`TOP_K`), the same 300-character snippet per page, 12 turns (24 multi-report), `read_page` cap 15,000 chars, max_tokens 4096, 24 workers, vLLM 0.34.0, Modal L40S, sandbox on (gVisor + inner wall).
- Grading: `harness.grade` / `grade_multi`, unchanged. D75 empty query = tool error, unchanged.
- Page set: the same frozen page set as the stacks (`page_labels_ctx.csv` on Modal).
- Prompt: unchanged except the search tool's description (system prompt line and the tool schema's `description`): "finds the pages of this report that contain the query's words (plain text match, no regex), most words matched first". `harness.use_grep_tool()`, tested to change nothing else.

## The only change: the search backend (`--search grep`)

- Query → keywords: NFKC, niqqud dropped, lower case, Hebrew gershayim/geresh and curly quotes unified to ASCII, digit commas dropped (1,234 → 1234), split on whitespace, edge punctuation stripped, keywords under 2 characters dropped, duplicates dropped.
- Pages of the current report only, same normalization; plain substring match (`in`), never a model-supplied regex.
- Score = number of distinct keywords found on the page; ties by page number; top 20 ranked, the agent sees the top 5 (as with every stack, which also ranks 20 and shows 5).
- No match → tool error `error: no page matches` (counted in `tool_errors`, like D75's empty query; the stacks never return an empty list, so their behaviour is unchanged).
- No Hebrew prefix stripping (that is BM25's tokenizer, part of the stacks), no context lines in the matched text (they are part of the stack's index; grep sees the page text the agent reads).
- Implemented in the harness (`slim.eval.harness.grep_search`), not in the sandbox. No embedder, no reranker server, no page embedding step.
- Search log per variant and sample as for the other arms: keywords, ranked pages with scores, time.

## Metrics (decided now)

**Primary:** answer accuracy on the 150 answerable questions, grep − MAKOR stack and grep − untrained stack, report-clustered paired bootstrap 95% CI (10,000 resamples, seed 0; samples averaged per question), against the existing D73 records (`r2-20261126-0905-9adb8db-qwen-all-samp-b512-r3-06b-s0`, `…-base-none`). No Holm: exploratory, two contrasts reported as they come.

**Secondary (point + clustered CI, descriptive):** search showed a gold page; right and cites a gold page; "not in report" on the 50 unanswerable; turns, searches per try, output tokens (median / p95); tool errors from empty grep results.

**Caveat to report with it:** the D73 arms ran at commits 9adb8db; this arm runs at a later commit with the D75 empty-query fix (9 commercial tries crashed on dev before it; the untrained and MAKOR arms had no such crashes). Same harness otherwise.

## Launch (not launched; Liran's call)

```bash
uvx modal run runs/modal_jobs/harness_r2.py --adapter none --search grep --variants b512 --k 3 --segment all --sampling
```

Writes `data/processed/harness/r2-<date>-<sha>-qwen-all-samp-b512-grep-none.jsonl`. Analysis with the unchanged report script, grep in the third slot ("makor − commercial" reads as MAKOR − grep, "commercial − untrained" as grep − untrained); copy `e2e_report-dev.json` aside first, the script overwrites it:

```bash
uv run python -m slim.eval.e2e_report dev r2-20261126-0905-9adb8db-qwen-all-samp-b512-base-none r2-20261126-0905-9adb8db-qwen-all-samp-b512-r3-06b-s0 r2-<grep stem>
```

Then `python -m slim.eval.track` for W&B (CLAUDE.md: every run with numbers).

## Cost estimate

D73 dev arms: ~1.1 h each on Modal L40S incl. start (~18 min per 200-question sample at 24 workers), at ~$1.95/hr ≈ $2.1 per arm (COST_MODEL). The grep arm skips the reranker server, the embedder and the page-embedding step, so ≈ 0.8 – 1.1 h → **≈ $1.6 – 2.2**, no API spend. More searches or turns from weaker search could push it toward the upper end.

## CPU dry run (no model, 2026-12-03)

The grep backend on the agent's first search query of every try in the D73 MAKOR dev record (345 answerable single-report tries, 3 samples): a gold page in the top 5 for 212 (61%), in the top 20 for 282 (82%), no empty result. For reference, the first search showed a gold page in 83% (MAKOR) and 68% (untrained) of tries in D73 (not the same measure: those queries were written against those stacks).
