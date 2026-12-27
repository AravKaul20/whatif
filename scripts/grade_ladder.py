"""Apply the chapter 2 rule to the exam's results. The rule is in docs/plans/chapter-2-many-kinds.md.

    python scripts/grade_ladder.py results/reaction_exam.json --out results/ladder.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

DRAWS = 5000


def spread(x):
    return np.quantile(x, [0.025, 0.975]).tolist()


def grade_ladder(rows):
    """rows: what reaction_exam.py wrote, for one kind of robot plan."""
    who = {r["who"]: r for r in rows}
    old = [n for n in who if n.startswith("head_plan_seed")]
    steps = {k: sorted(n for n in who if n.startswith(f"kinds{k}_")) for k in range(1, 6)}
    true = np.array(next(iter(who.values()))["true"])
    # Whole streets are redrawn, the same ones for every model, so that differences are compared fairly.
    pick = np.random.default_rng(0).integers(len(true), size=(DRAWS, len(true)))
    below = true[pick].sum(1)
    drawn = {n: 1 - np.array(r["wrong"])[pick].sum(1) / below for n, r in who.items()}
    luck = np.random.default_rng(1).integers(5, size=(DRAWS, 2, 5))  # beside the rule: redraw the models too

    def group(names):
        mean = np.mean([drawn[n] for n in names], 0)
        return {"score": float(np.mean([who[n]["score"] for n in names])), "range": spread(mean),
                "boldness": float(np.mean([who[n]["boldness"] for n in names])),
                "models": {n: who[n]["score"] for n in names}}, mean

    out, means = {"steps": {}}, {}
    for k, names in steps.items():
        out["steps"][k], means[k] = group(names)
    out["chapter 1"], _ = group(old)
    five, one = out["steps"][5], out["steps"][1]
    out["step 5 minus step 1"] = {"score": five["score"] - one["score"], "range": spread(means[5] - means[1])}
    every = lambda k: np.stack([drawn[n] for n in steps[k]])
    redrawn = [every(k)[luck[:, i], np.arange(DRAWS)[:, None]].mean(1) for i, k in enumerate((5, 1))]
    out["also redrawing models"] = {"step 5": spread(redrawn[0]), "step 5 minus step 1": spread(redrawn[0] - redrawn[1])}
    out["above zero"] = five["range"][0] > 0
    out["all five beat chapter 1"] = min(five["models"].values()) > max(out["chapter 1"]["models"].values())
    out["passed"] = out["above zero"] and out["all five beat chapter 1"]
    out["variety helps"] = out["step 5 minus step 1"]["range"][0] > 0
    out["humbler, not wiser"] = out["variety helps"] and not out["passed"] and five["boldness"] < one["boldness"]
    out["reachable"] = who["knows the rules"]["score"]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    rows = json.loads(args.results.read_text())
    out = {kind: grade_ladder([r for r in rows if r["plans"] == kind]) for kind in ("random", "go or stop")}
    for kind, g in out.items():
        print(f"\n{kind}" + ("" if kind == "random" else "   (beside the rule)"))
        for name, s in [("chapter 1", g["chapter 1"]), *((f"{k} kinds", v) for k, v in g["steps"].items())]:
            print(f"  {name:10s} {s['score']:+.3f}  ({s['range'][0]:+.3f} to {s['range'][1]:+.3f})  boldness {s['boldness']:.2f}   "
                  + " ".join(f"{v:+.2f}" for v in s["models"].values()))
        for key in ("step 5 minus step 1", "also redrawing models", "reachable"):
            print(f"  {key}: {g[key]}")
    for key in ("above zero", "all five beat chapter 1", "passed", "variety helps", "humbler, not wiser"):
        print(f"{key}: {out['random'][key]}")
    if args.out:
        args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
