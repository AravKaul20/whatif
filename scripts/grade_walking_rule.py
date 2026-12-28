"""Grade the later test of the rule for how people walk. The rules are in docs/plans/the-crossing.md.

    python scripts/grade_walking_rule.py results/walking_rule.json
"""
import json
import sys

import numpy as np

from grade_crossing_real import AHEAD, MAIN, grouped, ranges

if __name__ == "__main__":
    data = json.load(open(sys.argv[1]))
    trips, read = data["drives"], data["read"]
    print(f"{len(trips)} trips, {sum(r['n'][MAIN] for r in read)} guesses, {len(grouped(trips, lambda r: [1]))} blocks, runs {sorted({r['run'] for r in trips})}")
    for k in ("straight", "avoids", "longer", "follows"):
        print(f"   {k:9s} misses by, cm, at {AHEAD} s:", *(f"{100 * sum(r[k][j] for r in read) / sum(r['n'][j] for r in read):.1f}" for j in range(5)))
    for ask, new, old in (("1. Is the new rule closer than walking straight on?", "follows", "straight"), ("2. Does following add to the longer look?", "follows", "longer")):
        print(ask)
        for j, s in enumerate(AHEAD):
            d = ranges(grouped(read, lambda r: [r["n"][j], r[old][j], r[new][j]]), lambda x: 100 * (x[2] - x[1]) / x[0])
            print(f"   {s} s: {d[0]:+.1f} cm ({d[1]:+.1f} to {d[2]:+.1f})" + (f"   <- the rule: {'YES' if d[2] < 0 else 'NO'}" if j == MAIN else ""))
        print("   by run at 1.5 s:", ", ".join(f"{run} {100 * sum(r[new][MAIN] - r[old][MAIN] for r in read if r['run'] == run) / sum(r['n'][MAIN] for r in read if r['run'] == run):+.1f}" for run in sorted({r["run"] for r in read})))
    print("3. Does the robot with the new rule hit fewer people?")
    for k in [k for k in trips[0] if isinstance(trips[0][k], dict)]:
        v = {m: np.mean([t[k][m] for t in trips]) for m in ("hit", "touched", "took", "late")}
        print(f"   {k:26s} hit {v['hit']:.1%}  within 0.5 m {v['touched']:.1%}  within 0.3 m {np.mean([t[k]['closest'] < 0.3 for t in trips]):.1%}  {v['took']:.2f} s  late {v['late']:.1%}  in a wall {np.mean([t[k]['wall'] > 0.05 for t in trips]):.1%}")
    for new, old in (("new rule", "before"), ("longer look only", "before"), ("new rule", "new rule, no reactions")):
        h, t, w = (ranges(grouped(trips, lambda r: [1, f(r[new]) - f(r[old])]), lambda x: x[1] / x[0]) for f in (lambda q: q["hit"], lambda q: q["took"], lambda q: float(q["hit"] or q["wall"] > 0.05)))
        print(f"   {new} against {old}: hit {h[0] * 100:+.1f} points ({h[1] * 100:+.1f} to {h[2] * 100:+.1f}), time {t[0]:+.2f} s ({t[1]:+.2f} to {t[2]:+.2f}), hit or wall {w[0] * 100:+.1f} ({w[1] * 100:+.1f} to {w[2] * 100:+.1f})  {'YES' if h[2] < 0 and not t[1] > 0 else 'NO'}")
