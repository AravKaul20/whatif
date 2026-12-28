"""Grade the crossing's final test. The rule is in docs/plans/the-crossing.md.

    python scripts/grade_crossing.py results/crossing_final.json
"""
import json
import sys

import numpy as np

BASE, MAIN = "everyone keeps walking", "expects reactions, with a price"


def compare(row, base, draws=10_000):
    """Mean difference and its 95% range over crossings, for bumps, seconds and metres moved."""
    pick = np.random.default_rng(0).integers(len(base["hit"]), size=(draws, len(base["hit"])))
    out = {}
    for key in ("hit", "took", "pushed"):
        d = np.array(row[key], float) - np.array(base[key], float)
        out[key] = (d.mean(), *np.quantile(d[pick].mean(1), [0.025, 0.975]))
    return out


def passes(diff):
    return bool(diff["hit"][2] < 0 and not diff["took"][1] > 0)


if __name__ == "__main__":
    rows = {r["robot"]: r for r in json.load(open(sys.argv[1]))}
    for name, row in rows.items():
        print(f"{name:32s} hit someone {np.mean(row['hit']):5.1%}   {np.mean(row['took']):5.2f} s   moved people {np.mean(row['pushed']):.1f} m   ({len(row['hit'])} crossings)")
    for name, row in rows.items():
        if name != BASE:
            d = compare(row, rows[BASE])
            print(f"{name} against {BASE}:", "  ".join(f"{k} {100 ** (k == 'hit') * a:+.2f} ({100 ** (k == 'hit') * b:+.2f} to {100 ** (k == 'hit') * c:+.2f})" for k, (a, b, c) in d.items()))
    print("PASSED" if passes(compare(rows[MAIN], rows[BASE])) else "NOT PASSED")
