"""Could knowing how people react help the planner at all? No trained model is used.

    python scripts/planner_ceiling.py --out results/planner_ceiling.json

Three planners drive the same streets. "keeps walking" is the one to beat. The other two look inside
the simulator, which no real robot can: one knows where people are going, and one also knows how they
will react. If the last one is no better, no model of reactions can pass the Stage 2 gate here.
Seeds from 500000 are for trying things out. The gate gets its own.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from whatif.planner import Score, journey, keeps_walking, knows_everything
from whatif.street import make_street

PLANNERS = {"keeps walking": keeps_walking, "knows the way, not the reaction": knows_everything(react=False),
            "knows everything": knows_everything()}


def one(job):
    name, hit, seed, scenes, people = job
    return journey(make_street(seed, scenes, people), PLANNERS[name], seed, Score(hit=hit))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--parts", type=int, default=8, help="streets are made in this many parts")
    p.add_argument("--scenes", type=int, default=40, help="streets in each part")
    p.add_argument("--people", type=int, default=7)
    p.add_argument("--caution", type=float, nargs="+", default=[3, 10, 30], help="metres of progress a collision costs")
    p.add_argument("--seed", type=int, default=500_000)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    keys = [(name, hit) for hit in args.caution for name in PLANNERS]
    jobs = [(*key, args.seed + k, args.scenes, args.people) for key in keys for k in range(args.parts)]
    with ProcessPoolExecutor(args.workers) as pool:
        done = list(pool.map(one, jobs))
    summary = []
    for i, (name, hit) in enumerate(keys):
        crash, took, closest = (np.concatenate(x) for x in zip(*done[i * args.parts:(i + 1) * args.parts]))
        summary.append({"planner": name, "caution": hit, "scenes": len(crash), "collisions": crash.mean(),
                        "seconds": took.mean(), "never arrived": float((took >= 20).mean()),
                        "closest": float(np.median(closest)), "crash": crash.astype(int).tolist(), "took": took.tolist()})
        print(f"caution {hit:4.0f}  {name:32s} collisions {crash.mean():6.1%}   {took.mean():5.2f} s   "
              f"never arrived {(took >= 20).mean():.1%}   closest (median) {np.median(closest):.2f} m", flush=True)
    if args.out:
        args.out.write_text(json.dumps(summary))


if __name__ == "__main__":
    main()
