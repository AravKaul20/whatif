"""Apply the chapter 3 rule to the exam's results. The rule is in docs/plans/chapter-3-getting-to-know-you.md.

    python scripts/grade_memory.py results/memory_exam.json --out results/memory_grade.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

DRAWS = 5000
HALF_WAY = 0.45  # half of 0.90, fixed in the plan


def spread(x):
    return np.quantile(x, [0.025, 0.975]).tolist()


def verdict(own_low, gap_low, all_better, score):
    if gap_low > 0 and all_better:
        if own_low > 0:
            return "it learns who it is facing" if score >= HALF_WAY else "it learns something about who it is facing"
        return "it can tell people apart, but not well enough to predict them"
    return "watching someone first did not help with people from another world"


def grade_memory(rows):
    """rows: what memory_exam.py wrote, for one kind of robot plan."""
    true = np.array(rows[0]["true"])
    # Whole streets are redrawn, the same ones for every model and memory, so differences are compared fairly.
    pick = np.random.default_rng(0).integers(len(true), size=(DRAWS, len(true)))
    below = true[pick].sum(1)
    groups = {}
    for r in rows:
        name = r["who"].rsplit("_", 1)[0] if r["memory"] or r["who"].startswith("kinds5") else r["who"]
        key = {"own": f"{r['meetings']} meetings", "stranger": "stranger's meetings",
               "same kind": "same kind's", "other kind": "other kind's"}.get(r["memory"], name)
        groups.setdefault(key, {})[r["who"]] = r
    out, drawn = {"people": rows[0]["people"], "groups": {}}, {}
    for key, models in groups.items():
        wrong, size = (np.array([r[x] for r in models.values()]) for x in ("wrong", "size"))
        scores = 1 - wrong.sum(1) / true.sum()
        boldness = (size.sum(1) / true.sum()) ** 0.5
        drawn[key] = np.mean([1 - w[pick].sum(1) / below for w in wrong], 0)
        out["groups"][key] = {
            "score": float(scores.mean()), "range": spread(drawn[key]), "boldness": float(boldness.mean()),
            # S = 2cb - b^2, so the match in direction is c = (S + b^2) / 2b
            "direction": float(np.mean((scores + boldness ** 2) / (2 * np.maximum(boldness, 1e-9)))),
            "models": dict(zip(models, scores.tolist()))}
    own, other, none = (out["groups"][k] for k in ("3 meetings", "stranger's meetings", "0 meetings"))
    minus = lambda a, b: {"score": out["groups"][a]["score"] - out["groups"][b]["score"], "range": spread(drawn[a] - drawn[b])}
    out["own minus stranger's"] = minus("3 meetings", "stranger's meetings")
    out["own minus none"] = minus("3 meetings", "0 meetings")
    out["same kind's minus other kind's"] = minus("same kind's", "other kind's")
    out["1. above zero"] = own["range"][0] > 0
    out["2. own beats stranger's"] = out["own minus stranger's"]["range"][0] > 0
    out["3. in every model"] = all(own["models"][m] > other["models"][m] for m in own["models"])
    out["passed"] = out["1. above zero"] and out["2. own beats stranger's"] and out["3. in every model"]
    out["verdict"] = verdict(own["range"][0], out["own minus stranger's"]["range"][0], out["3. in every model"], own["score"])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    rows = json.loads(args.results.read_text())
    out = {kind: grade_memory([r for r in rows if r["plans"] == kind]) for kind in ("random", "go or stop")}
    for kind, g in out.items():
        print(f"\n{kind}, {g['people']} people" + ("" if kind == "random" else "   (beside the rule)"))
        for name, s in g["groups"].items():
            print(f"  {name:20s} {s['score']:+.3f}  ({s['range'][0]:+.3f} to {s['range'][1]:+.3f})  boldness {s['boldness']:.2f}"
                  f"  direction {s['direction']:+.2f}   " + " ".join(f"{v:+.2f}" for v in s["models"].values()))
        for key in ("own minus stranger's", "own minus none", "same kind's minus other kind's"):
            print(f"  {key}: {g[key]['score']:+.3f}  ({g[key]['range'][0]:+.3f} to {g[key]['range'][1]:+.3f})")
    for key in ("1. above zero", "2. own beats stranger's", "3. in every model", "passed", "verdict"):
        print(f"{key}: {out['random'][key]}")
    if args.out:
        args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
