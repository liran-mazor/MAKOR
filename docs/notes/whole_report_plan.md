# Whole report in the prompt: exploratory search arm (paper 2), plan

Written 2026-12-03, before any API call. **Exploratory. Dev split only** (115 answerable
single-report questions, 38 reports, `data/processed/sealed_run/dev/`). Nothing under
`data/processed/test/` is read. Not part of the D75/D77 pre-registered family; no Holm or BH.

## Question

Does a long-context frontier model, handed the entire report, pick the gold pages better than
our search stacks? It is the "why not just put the whole report in the prompt?" baseline a
reviewer will ask about.

## Model and prompt

- Model `claude-sonnet-5-5` (1M context), adaptive thinking (always on), effort `medium`,
  `max_tokens` 16000, streaming. No server-side refusal fallback: a fallback model would put a
  second model inside the arm; a refusal is logged and scored as an empty list.
- System, block 1 (fixed instruction): you are given one financial report as pages, each wrapped
  `<page id="...">...</page>` in page order; answer with the ids of the pages most likely to hold
  the information needed to answer the question, best first, at most 10, only ids that appear.
- System, block 2 (cached, `cache_control` ephemeral 5 min): the report, every page of
  `corpus.jsonl` for that filing, in page-number order, as `<page id="{page_id}">\n{text}\n</page>`.
  `text` is the exact page text our stacks read.
- User: the question.
- Output: structured outputs (`output_config.format`, JSON schema)
  `{"pages": [string, ...]}`; the first 10 entries are kept.
- Prompt hash = sha256 of the instruction text + the schema, logged with every row.

## Splitting rule (fixed now)

- Limit: the model's `max_input_tokens` from the Models API minus 50,000 tokens of headroom.
  Token counts come from `messages.count_tokens` on the exact system blocks plus the longest
  question of that report.
- A report over the limit is cut into n contiguous parts of equal page count, n = 2, 3, ... the
  smallest that makes every part fit ("halves" when n = 2). Each part is asked the question on its
  own and returns its top 10.
- Merge: interleave by rank, part 1 first: p1[0], p2[0], ..., p1[1], p2[1], ...; duplicates
  dropped; cut at 10. Split questions are recorded (`split` = n in the log).
- Invented ids: any id not among the pages shown in that call is dropped and counted.

## Run

- Questions grouped by report, back to back, one report (one part) at a time, so calls 2..k of
  a report read the cache; check `cache_read_input_tokens`.
- Retries: the SDK's own (429, 5xx, connection), `max_retries` 6.
- Log per call to `data/processed/whole_report/calls.jsonl.gz`: question id, part, raw text,
  parsed pages, kept pages, invented count, stop_reason, input / cache write / cache read /
  output tokens, latency, model, prompt hash, date.
- Ranked lists to `data/processed/whole_report/ranked.json`.

## Cost cap

Before the full run: count tokens for every report, estimate $ at Sonnet 5.5 list prices
(input $2/M, cache write 1.25x = $2.50/M, cache read $0.10/M, output $10/M; skill pricing table,
checked 2026-12-03): first question of each part pays the write, the rest pay reads, plus
~4K output tokens per call. **If the estimate is above $80: stop, report the estimate, run
nothing.** Smoke test on 2 questions first.

## Metrics and comparisons (fixed now)

- Arms: whole-report; MAKOR stack `06b-s0@20:hyb:ft-b`; untrained stack
  `06b-base@20:hyb:bgem3`; Gemini + Cohere `cohere@20:hyb:gemini`.
- Per arm: r@10 (primary), value@10, nDCG@10, MRR@10, with `sealed_run.per_question` / `_vals`.
- Comparisons: whole-report minus MAKOR stack, whole-report minus untrained stack, on r@10 and
  value@10; paired, report-clustered bootstrap (`sealed_run.resamples`, 10,000 resamples,
  seed 0), 95% percentile intervals via `sealed_run.compare`. The question-level interval is
  reported beside it.
- Also: $ per question (actual usage x list prices), median and p95 latency per call.
- Caveat stated up front: whole-report returns at most 10 pages, so r@20 is not comparable and
  is not reported.
- W&B: project `makor-search`, tags exploratory, dev, whole-report; config model, effort,
  commit SHA, prompt hash, seed 0.

## Amendment after the 2-question smoke test (2026-12-03, before the full run)

The smoke test (questions 1 and 2, altshuler_2026_Q2) returned 4 pages each under "at most 10".
The brief asks for the 10 pages most likely to hold the answer, and every other arm is scored
on a full top 10, so the instruction now says "best first. Return exactly 10 page ids, fewer only
if the report has fewer than 10 pages." Gold pages were not looked at. The two smoke calls are
kept in `smoke_calls.jsonl.gz` and are not scored; the full run starts from zero with the new
prompt hash.
