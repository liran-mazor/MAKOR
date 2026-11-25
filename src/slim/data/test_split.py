"""Seen / unseen split of the test reports for continued pretraining (D71).

Half the 25 Q3 2026 reports go into the pretraining corpus (seen), half do not.
Random within each industry group from a fixed seed; Phoenix is always seen; the six
issuers with no dev filing are split 3 / 3. Draws are repeated with the next sub-seed
until that balance holds, and the number of draws is logged.

    uv run python -m slim.data.test_split   # writes data/test_split.csv
"""

import csv
import random
from pathlib import Path

SEED = 0
GROUPS = {  # 25 issuers, Q3 2026
    "bank": ["poalim", "leumi", "discount", "mizrahi", "jerusalem", "benleumi"],
    "insurer": ["phoenix", "harelinvest", "menoraholdings", "migdal", "clal", "ayalon", "libra"],
    "capital_market": ["altshuler", "meitav", "morinvest", "morgemel", "ibi", "tase"],
    "credit": ["isracard", "max", "mimunyashir", "opal", "peninsula", "phoenixgamma"],
}
ALWAYS_SEEN = {"phoenix"}
NO_DEV = {"benleumi", "morgemel", "max", "mimunyashir", "opal", "peninsula"}  # no dev filing


def draw(rng: random.Random) -> set[str]:
    seen = set(ALWAYS_SEEN)
    for names in GROUPS.values():
        k = len(names) // 2  # odd group (insurers): the extra report stays unseen
        pool = [n for n in names if n not in ALWAYS_SEEN]
        need = k - len(seen & set(names))
        seen |= set(rng.sample(sorted(pool), need))
    return seen


def split() -> tuple[set[str], int]:
    for tries in range(1, 1000):
        seen = draw(random.Random(SEED * 1000 + tries))
        if len(seen & NO_DEV) == len(NO_DEV) // 2:
            return seen, tries
    raise RuntimeError("no balanced draw")


def main() -> None:
    seen, tries = split()
    out = Path("data/test_split.csv")
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["company", "group", "slice", "in_dev"])
        for g, names in GROUPS.items():
            for n in names:
                w.writerow([n, g, "seen" if n in seen else "unseen", n not in NO_DEV])
    print(f"seed {SEED}, draw {tries}: {len(seen)} seen, {25 - len(seen)} unseen -> {out}")


if __name__ == "__main__":
    main()
