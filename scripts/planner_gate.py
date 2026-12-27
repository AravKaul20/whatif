"""Grade the Stage 2 gate from the two result files. The rule is in docs/EXPERIMENTS.md.

    python scripts/planner_gate.py results/planner_gate.json results/planner_gate_margins.json

Both files must come from the same streets: the same --seed, --streets and --batch.
"""
import json
import sys

import numpy as np


def difference(ours, theirs, draws=10_000, seed=0):
    """Mean of ours - theirs over streets, and its 95% range from redrawing whole streets."""
    gap = np.asarray(ours, float) - np.asarray(theirs, float)
    pick = np.random.default_rng(seed).integers(len(gap), size=(draws, len(gap)))
    return gap.mean(), *np.quantile(gap[pick].mean(1), [0.025, 0.975])


def as_careful(took, margins):
    """The most hurried "keeps walking" that takes at least as long as we do. None if they are all faster."""
    slower = [m for m in margins if np.mean(m["took"]) >= np.mean(took)]
    return min(slower, key=lambda m: np.mean(m["took"])) if slower else None


def main():
    rows, margins = (json.load(open(f)) for f in sys.argv[1:3])
    base = next(r for r in rows if r["planner"] == "keeps walking")
    same = next(m for m in margins if m["margin"] == 0.1)
    assert same["crash"] == base["crash"] and same["took"] == base["took"], "the two files are not from the same streets"
    say = lambda name, a, b: print(f"  {name:34s} collisions {100 * a[0]:+.1f} points ({100 * a[1]:+.1f} to {100 * a[2]:+.1f})"
                                   f"   time {b[0]:+.2f} s ({b[1]:+.2f} to {b[2]:+.2f})")
    print(f"{len(base['crash'])} streets. keeps walking: {np.mean(base['crash']):.1%}, {np.mean(base['took']):.2f} s")
    ours = {}
    for kind in ("model, plan", "model, no plan"):
        each = [r for r in rows if r["planner"] == kind]
        crash, took = (np.mean([r[k] for r in each], 0) for k in ("crash", "took"))
        ours[kind] = crash, took
        print(f"\n{kind}: {crash.mean():.1%}, {took.mean():.2f} s")
        for r in each:
            say(f"seed {r['model']} against keeps walking", difference(r["crash"], base["crash"]), difference(r["took"], base["took"]))
        hit, late = difference(crash, base["crash"]), difference(took, base["took"])
        say("average against keeps walking", hit, late)
        fewer = hit[2] < 0 and all(np.mean(r["crash"]) < np.mean(base["crash"]) for r in each)
        print(f"  fewer collisions: {fewer}   not slower: {late[0] <= 0}   gate: {'PASSED' if fewer and late[0] <= 0 else 'NOT PASSED'}")
        other = as_careful(took, margins)
        if other:
            print(f"  as slow, by caution alone: {other['margin']} m, {np.mean(other['crash']):.1%}, {np.mean(other['took']):.2f} s")
            say("average against that", difference(crash, other["crash"]), difference(took, other["took"]))
    print()
    say("with the plan against without", *(difference(ours["model, plan"][i], ours["model, no plan"][i]) for i in (0, 1)))


if __name__ == "__main__":
    main()
