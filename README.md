# SLiM

**S**mall **Li**ran **M**azor — a Hebrew-first financial-report QA agent.

A small model reads TASE company filings (MAGNA), finds the relevant table rows, calls a sandboxed Python tool for the math, and answers in Hebrew with a page/row citation.

## Goal

Within X points of GPT-5.5 on a held-out Hebrew filings set, at a fraction of the cost per 1K tasks.

## Models

- `Qwen3-4B` vs `DictaLM-3.0-1.7B` (Hebrew-native)
- Versions: `SLiM-Fin-1.7B`, `SLiM-Fin-4B`

## Roadmap

0. **Warmup:** GSM8K GRPO, reproduce the reference curve
1. **Baseline:** base models + Python tool
2. **Held-out set:** MAGNA filings, computed answers
3. **SFT:** tool-call format
4. **GRPO:** multi-turn, capped turns
5. **Scale:** 1.7B → 4B
6. **Eval:** paired runs, error bars, fair GPT-5.5 baseline, citation check
7. **Cost:** $/1K tasks, latency
8. **Writeup:** wins, losses, reward hacks found

## Layout

- `warmup/`: GSM8K GRPO
- `data/`: MAGNA scraping and parsing (raw data not committed)
- `train/`: SFT + GRPO
- `eval/`: harness, baselines, reports

## Data policy

Public data only (MAGNA / Maya). No employer data.
