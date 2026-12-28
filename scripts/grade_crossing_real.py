"""Grade the test among recorded people. The rules are in docs/plans/the-crossing.md.

    python scripts/grade_crossing_real.py results/crossing_real.json data/juelich/test.json
"""
import json
import sys

import numpy as np

AHEAD, MAIN, BLOCK = (0.5, 1, 1.5, 2, 3), 2, 200  # seconds ahead, the one the rule is about, frames in a block


def ranges(blocks, value, draws=10_000):
    """value(sums) and its 95% range. Whole blocks of 20 s are redrawn, because moments close together are alike."""
    keys = sorted(set(blocks))
    sums = np.array([np.sum([v for b, v in blocks_items(blocks) if b == k], 0) for k in keys])
    pick = np.random.default_rng(0).integers(len(keys), size=(draws, len(keys)))
    return value(sums.sum(0)), *np.quantile([value(sums[p].sum(0)) for p in pick], [0.025, 0.975])


def blocks_items(blocks):
    return [(b, v) for b, vs in blocks.items() for v in vs]


def grouped(rows, numbers):
    out = {}
    for r in rows:
        out.setdefault((r["run"], r["t"] // BLOCK), []).append(np.array(numbers(r), float))
    return out


def own_closeness(run, reach=5.6, far=4.0):
    """How close real people come to someone else on a walk of at least 4 m through the picture."""
    who = {}
    for f in run["frames"]:
        a = np.array(f, float).reshape(-1, 3)
        a = a[(np.abs(a[:, 1:]) < reach).all(1)]
        if len(a) < 2:
            continue
        d = np.linalg.norm(a[:, None, 1:] - a[None, :, 1:], axis=-1) + 9 * np.eye(len(a))
        for (i, x, y), m in zip(a, d.min(1)):
            w = who.setdefault(i, [x, y, x, y, 9.0])
            w[2], w[3], w[4] = x, y, min(w[4], m)
    return np.array([w[4] for w in who.values() if np.hypot(w[2] - w[0], w[3] - w[1]) > far])


if __name__ == "__main__":
    data, recorded = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
    trips, read = data["drives"], data["read"]
    near = np.concatenate([own_closeness(r) for r in recorded.values()])
    print(f"{len(trips)} trips and {sum(r['n'][MAIN] for r in read)} guesses in {len(grouped(trips, lambda r: [1]))} blocks, runs {sorted({r['run'] for r in trips})}")
    print(f"the people themselves: {len(near)} walks, within 0.5 m of someone {np.mean(near < 0.5):.0%}, within 0.3 m {np.mean(near < 0.3):.0%}")
    robots = [k for k in trips[0] if isinstance(trips[0][k], dict)]
    for k in robots:
        v = {m: np.mean([t[k][m] for t in trips]) for m in ("hit", "touched", "took", "late")}
        print(f"{k:58s} hit {v['hit']:.1%}  within 0.5 m {v['touched']:.1%}  within 0.3 m {np.mean([t[k]['closest'] < 0.3 for t in trips]):.1%}  {v['took']:.2f} s  not there after 25 s {v['late']:.1%}  worst wall {max(t[k]['wall'] for t in trips)}")

    print("1. Does it read real people better if it expects them to avoid each other?")
    for j, s in enumerate(AHEAD):
        d = ranges(grouped(read, lambda r: [r["n"][j], r["straight"][j], r["avoids"][j]]), lambda x: (x[2] - x[1]) / x[0])
        n, a, b = (sum(r[k][j] for r in read) for k in ("n", "straight", "avoids"))
        print(f"   {s} s ahead: straight on {a / n:.3f} m, avoiding {b / n:.3f} m, difference {d[0] * 100:+.1f} cm ({d[1] * 100:+.1f} to {d[2] * 100:+.1f})" + (f"   <- the rule: {'YES' if d[2] < 0 else 'NO'}" if j == MAIN else ""))
    print("2. Does the page's robot hit fewer people than the first version?")
    for new, old in (("page robot", "first version"), ("page robot", "page robot, no reactions"), ("page robot, no reactions", "page robot, no reactions, people do not avoid each other")):
        h, t = (ranges(grouped(trips, lambda r: [1, r[new][m] - r[old][m]]), lambda x: x[1] / x[0]) for m in ("hit", "took"))
        print(f"   {new} against {old}: hit {h[0] * 100:+.1f} points ({h[1] * 100:+.1f} to {h[2] * 100:+.1f}), time {t[0]:+.2f} s ({t[1]:+.2f} to {t[2]:+.2f})  {'YES' if h[2] < 0 and not t[1] > 0 else 'NO'}")
