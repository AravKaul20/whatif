"""Can the simple sideways test find a reaction we planted? See src/whatif/sideways.py.

    python scripts/sideways_test.py --scenario 3 --out results/sideways_planted_sc3.json

Every robot here comes from another recording, so nobody can have reacted to it. The only
reaction is the one we plant. This never looks at how people moved around their own robot,
so it says nothing about people, and leaves that question untouched for later.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from whatif.planted import step_aside
from whatif.sideways import away_share, shuffle_robots

# name: (step in metres, share of people who react, first seed). Seeds never overlap.
CASES = {"0.6 m, everyone": (0.6, 1.0, 10_000), "0.3 m, everyone": (0.3, 1.0, 20_000),
         "0.6 m, half the people": (0.6, 0.5, 30_000), "nothing planted": (0.0, 1.0, 40_000)}
scenes = {}


def load(path, scenario):
    f = np.load(path)
    keep = f["scenario"].astype(str) == scenario
    scenes.update(root=f["root"][keep].astype(float), robot=f["robot"][keep].astype(float),
                  run=f["run"][keep].astype(str))


def one(job):
    seed, metres, share = job
    robot = shuffle_robots(scenes["robot"], scenes["run"], seed)
    root = scenes["root"]
    if metres:
        reacts = np.random.default_rng(seed).random(len(root)) < share
        root = root + step_aside(root, robot, metres) * reacts[:, None, None]
    return away_share(root, robot, scenes["run"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenes", type=Path, default=Path("data/thor_magni.npz"))
    p.add_argument("--scenario", default="3")
    p.add_argument("--luck", type=int, default=400, help="shuffles that show what luck looks like")
    p.add_argument("--tries", type=int, default=200, help="shuffles per planted reaction")
    p.add_argument("--first-seed", type=int, default=0, help="1000000 for trying things out")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    jobs = [(args.first_seed + k, 0.0, 1.0) for k in range(args.luck)]
    jobs += [(args.first_seed + first + k, metres, share)
             for metres, share, first in CASES.values() for k in range(args.tries)]
    with ProcessPoolExecutor(args.workers, initializer=load, initargs=(args.scenes, args.scenario)) as pool:
        result = np.array(list(pool.map(one, jobs, chunksize=10)))
    share, people = result[:, 0], result[:, 1]
    luck = share[:args.luck]
    bar = float(np.quantile(luck, 0.95))
    print(f"scenario {args.scenario}, robots from other recordings, about {people[:args.luck].mean():.0f} people")
    print(f"by luck: {luck.mean():.1%} end up further away, and 1 in 20 shuffles gives more than {bar:.1%}")
    summary = {"scenario": args.scenario, "people": people[:args.luck].mean(), "luck_mean": luck.mean(),
               "bar": bar, "luck": luck.tolist(), "cases": {}}
    for i, name in enumerate(CASES):
        tries = share[args.luck + i * args.tries:][:args.tries]
        found = float((tries > bar).mean())
        summary["cases"][name] = {"mean_share": tries.mean(), "found": found, "shares": tries.tolist()}
        print(f"{name:24s} {tries.mean():.1%} end up further away, found in {found:.0%} of {args.tries} tries")
    args.out.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
