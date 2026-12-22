# Reward hacks

Every way the model scored reward without doing the task, logged **as it's found**. Each entry records the symptom, a real rollout, and the fix. This becomes the "what went wrong" section of the report.

## Entry template

```
## H<n> — <short name> (<date>, run <W&B ID>, step <N>)
Symptom:  what the metrics showed
Example:  the actual rollout (trimmed)
Cause:    why the reward allowed it
Fix:      reward/data/env change + the test added for it
```

## Expected before training (write a failing test for each first)

Tests: `tests/test_rewards.py` (2026-12-22). Covered: number spraying, citation spraying (more than 3 pages scores 0), hardcoded math (fails the grounding check), tool avoidance as a way around grounding. Language drift does not apply (the answer is a number); tool spam is bounded by the 12-turn cap.

- **Number spraying:** list several numbers so a loose parser finds the right one.
- **Citation spraying:** cite every row so a recall-only citation check passes.
- **Hardcoded math:** type numbers into `python` without reading them from the table.
- **Language drift:** answer in English.
- **Tool avoidance / tool spam:** zero tool calls, or calls up to the cap.
- **Verifier false positives:** the answer checker accepts something wrong.

## Found

_None yet._
