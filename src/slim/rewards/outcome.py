"""GRPO rewards (D19, D55, D93): one pass/fail grade, and the repair arm's grounded version.

`reward` is the eval grade itself, the same rule as the SFT keep rule (D27): 1 if the number is
right and the cited pages hold it (or the model correctly says it is not in the report), else 0.
No format term and no penalty for wrong answers (D19, 2026-12-22). Citing more than `max_pages`
pages scores 0, so citing every page cannot pass the support check (citation spraying).

`grounded` is the D55 check: the numbers the model used must be printed on the pages it cited.
Used numbers are the literals in its sandbox code; with no code, the final value itself (so
skipping the sandbox is no way around the check). `repair_reward` = reward x grounded, so the
check never pays a wrong answer.
"""

import ast

from slim.eval.harness import NUM, TOL, as_pages, flag, grade, number, page_numbers


def _cited(rec: dict) -> list[int]:
    return as_pages((rec.get("final") or {}).get("pages")) or []


def reward(q: dict, rec: dict, page_text: dict[str, str], max_pages: int) -> float:
    """Pass/fail grade of one rollout (`rec` as the harness writes it, `q` in harness form)."""
    final = rec.get("final")
    if final is not None and not flag(final.get("not_in_report")) and len(_cited(rec)) > max_pages:
        return 0.0
    g = grade(q, final, page_text)
    return float(g["correct"] and (g["cited_ok"] or q["type"] == "unanswerable"))


def code_numbers(code: str) -> list[float]:
    """Numeric literals in sandbox code, sign dropped; a regex fallback if it does not parse."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return [abs(v) for v in map(number, NUM.findall(code)) if v is not None]
    return [
        abs(float(n.value))
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float)
    ]


def _on_page(v: float, found: set[float], scales: tuple[float, ...]) -> bool:
    return any(abs(v * s - f) <= TOL * abs(f) for f in found for s in scales)


def grounded(
    q: dict,
    rec: dict,
    page_text: dict[str, str],
    trivial: set[float],
    scales: tuple[float, ...],
) -> bool:
    """D55: every number used (code literals, else the final value) is printed on a cited page,
    allowing a rescale by any of `scales` (40.651 million = 40,651 thousand). Literals in
    `trivial` (0, 1, 100, ...) are exempt. Abstentions and unanswered rollouts pass: the grade
    alone scores them."""
    final = rec.get("final")
    if final is None or flag(final.get("not_in_report")):
        return True
    texts = (page_text.get(f"{q['filing']}_p{p}", "") for p in _cited(rec))
    found = set().union(*map(page_numbers, texts))
    codes = [
        str((c.get("args") or {}).get("code", ""))
        for c in rec.get("tool_calls", [])
        if c.get("name") == "python"
    ]
    if codes:
        used = [v for c in codes for v in code_numbers(c) if v not in trivial]
    else:
        v = number(final.get("value", ""))
        used = [] if v is None else [abs(v)]
    return all(_on_page(v, found, scales) for v in used)


def repair_reward(
    q: dict,
    rec: dict,
    page_text: dict[str, str],
    max_pages: int,
    trivial: set[float],
    scales: tuple[float, ...],
) -> float:
    """Repair arm (D93): the pass/fail grade times the grounding check."""
    r = reward(q, rec, page_text, max_pages)
    return r * float(grounded(q, rec, page_text, trivial, scales)) if r else 0.0
