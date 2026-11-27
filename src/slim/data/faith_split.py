"""Seen / unseen split of the faithfulness reports for continued pretraining (D71).

Same rule as the test split (`test_split.py`): half the 20 Q3 2026 faithfulness reports go
into the pretraining corpus (seen), random within each group from a fixed seed, one draw.
An odd group's extra report stays unseen. None of these issuers has a dev filing and none is
Phoenix, so the test split's two constraints do not apply.

    uv run python -m slim.data.faith_split   # writes data/faith_split.csv
"""

import csv
import random
from pathlib import Path

SEED = 0
GROUPS = {  # 20 issuers, Q3 2026 (DATA_CARD)
    "finance": [
        "orsh", "idi", "analyst", "sraccord", "greystone", "weshare",
        "yaakov", "malran", "manif", "navi", "castlen",
    ],
    "real_sector": [
        "azrieli", "melisron", "bezeq", "delek", "strauss", "big", "opc", "shapir", "elal",
    ],
}  # fmt: skip


def split() -> set[str]:
    rng = random.Random(SEED)
    seen: set[str] = set()
    for names in GROUPS.values():
        seen |= set(rng.sample(sorted(names), len(names) // 2))
    return seen


def main() -> None:
    seen = split()
    out = Path("data/faith_split.csv")
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["company", "group", "slice"])
        for g, names in GROUPS.items():
            for n in names:
                w.writerow([n, g, "seen" if n in seen else "unseen"])
    n = sum(map(len, GROUPS.values()))
    print(f"seed {SEED}: {len(seen)} seen, {n - len(seen)} unseen -> {out}")


if __name__ == "__main__":
    main()
