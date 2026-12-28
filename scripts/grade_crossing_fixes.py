"""Grade the final test of the three fixes. The rules are in docs/plans/the-crossing.md.

    python scripts/grade_crossing_fixes.py results/crossing_fixes.json
"""
import json
import sys
from math import comb

import numpy as np

from grade_crossing import passes

QUESTIONS = [("Do the fixes help?", "new robot", "old robot"), ("Does expecting reactions still help?", "new robot", "new robot, no reactions")]
LIFELIKE = [("Does the page's robot still beat the first version?", "before", "first version"), ("Is the rule learned from real people better?", "new rule", "before"),
            ("Does expecting reactions help?", "new rule", "new rule, no reactions")]


def compare(row, base, draws=10_000):
    pick = np.random.default_rng(0).integers(len(base["hit"]), size=(draws, len(base["hit"])))
    d = {k: np.array(row[k], float) - np.array(base[k], float) for k in ("hit", "took", "made_way")}
    return {k: (v.mean(), *np.quantile(v[pick].mean(1), [0.025, 0.975])) for k, v in d.items()}


def luck(a, b):
    """Only crossings where exactly one robot hit someone: how often would a split this uneven come up by chance?"""
    n = a + b
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2**n)


if __name__ == "__main__":
    rows = {r["robot"]: r for r in json.load(open(sys.argv[1]))}
    for name, r in rows.items():
        print(f"{name:26s} hit someone {np.mean(r['hit']):5.1%}  {np.mean(r['took']):5.2f} s  made way {np.mean(r['made_way']):.1f}  gave up {sum(r['late'])}  ({len(r['hit'])} crossings, {r['people']} people)")
    for ask, new, old in LIFELIKE if "before" in rows else QUESTIONS:
        d, a, b = compare(rows[new], rows[old]), np.array(rows[new]["hit"]), np.array(rows[old]["hit"])
        only_new, only_old = int((a > b).sum()), int((b > a).sum())
        print(f"{ask} {'YES' if passes(d) else 'NO'}")
        print("   ", "  ".join(f"{k} {m * u:+.2f} ({lo * u:+.2f} to {hi * u:+.2f})" for k, u in (("hit", 100), ("took", 1), ("made_way", 1)) for m, lo, hi in [d[k]]))
        print(f"    only the first hit someone: {only_new}, only the second: {only_old}, p = {luck(only_new, only_old):.2g}")
