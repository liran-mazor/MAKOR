"""Bootstrap 95% CIs for D89's serving latency gaps (measurement, trace M, 16 streams, 3 runs).
Question latency is paired by question (mean over the 3 runs, questions kept in every run of
every setup). Search calls cannot be paired (the request counter depends on timing), so they are
resampled per setup; calls within one question are correlated, so those CIs are a bit narrow.
Usage: python -m slim.serve.ci [data/processed/serving]"""

import json
import sys

import numpy as np

W, B = 50, 10000


def main(root: str = "data/processed/serving") -> None:
    rng = np.random.default_rng(0)
    path = root + "/measure-l40s-{s}/{s}-r{r}_c16_log.json"
    logs = {s: [json.load(open(path.format(s=s, r=r))) for r in (1, 2, 3)] for s in "ABC"}
    e2e = {}
    for s, runs in logs.items():
        per = {}
        for log in runs:
            for q in log["questions"]:
                if q["first_seq"] >= W:
                    per.setdefault(q["rid"], []).append(q["t1"] - q["t0"])
        e2e[s] = {k: np.mean(v) for k, v in per.items() if len(v) == 3}
    rids = sorted(set.intersection(*[set(v) for v in e2e.values()]))
    E = {s: np.array([e2e[s][r] for r in rids]) for s in "ABC"}
    S = {
        s: np.array(
            [
                r["t1"] - r["t0"]
                for log in runs
                for r in log["requests"]
                if r["job"] == "search" and r["seq"] >= W
            ]
        )
        for s, runs in logs.items()
    }
    print("paired questions", len(rids), "search calls", {s: len(v) for s, v in S.items()})
    for a, b in [("C", "A"), ("C", "B"), ("B", "A")]:
        for p in (50, 95):
            idx = rng.integers(0, len(rids), (B, len(rids)))
            d = np.percentile(E[a][idx], p, axis=1) - np.percentile(E[b][idx], p, axis=1)
            est = np.percentile(E[a], p) - np.percentile(E[b], p)
            lo, hi = np.percentile(d, [2.5, 97.5])
            print(f"question p{p} {a}-{b}: {est:+.1f} s ({lo:+.1f} – {hi:+.1f})")
            xa, xb = S[a], S[b]
            ia = rng.integers(0, len(xa), (B, len(xa)))
            ib = rng.integers(0, len(xb), (B, len(xb)))
            d = np.percentile(xa[ia], p, axis=1) - np.percentile(xb[ib], p, axis=1)
            est = np.percentile(xa, p) - np.percentile(xb, p)
            lo, hi = np.percentile(d, [2.5, 97.5])
            print(f"search p{p} {a}-{b}: {est:+.1f} s ({lo:+.1f} – {hi:+.1f})")


if __name__ == "__main__":
    main(*sys.argv[1:])
