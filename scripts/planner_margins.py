"""Is a model better than plain caution? "Everyone keeps walking", told to keep more and more distance.

    python scripts/planner_margins.py --out results/planner_margins.json

Same streets as scripts/planner_compare.py, so the results can be put side by side. No trained model, no GPU.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from whatif.planner import Score, journey, keeps_walking
from whatif.street import make_street


def one(job):
    margin, seed, streets, people = job
    return journey(make_street(seed, streets, people), keeps_walking, seed, Score(margin=margin))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--margins", type=float, nargs="+", default=[0.1, 0.15, 0.2, 0.3, 0.4, 0.5])
    p.add_argument("--streets", type=int, default=120)
    p.add_argument("--people", type=int, default=7)
    p.add_argument("--seed", type=int, default=600_000)
    p.add_argument("--batch", type=int, default=40)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    parts = args.streets // args.batch
    jobs = [(m, args.seed + k, args.batch, args.people) for m in args.margins for k in range(parts)]
    with ProcessPoolExecutor(8) as pool:
        done = list(pool.map(one, jobs))
    rows = []
    for i, margin in enumerate(args.margins):
        hit, took, _ = (np.concatenate(x) for x in zip(*done[i * parts:(i + 1) * parts]))
        rows.append({"margin": margin, "collisions": hit.mean(), "seconds": took.mean(), "crash": hit.astype(int).tolist(), "took": took.tolist()})
        print(f"keeps walking, {margin:.2f} m of space  collisions {hit.mean():5.1%}   {took.mean():5.2f} s", flush=True)
    if args.out:
        args.out.write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
