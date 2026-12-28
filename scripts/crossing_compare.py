"""Does it help a robot to expect reactions at a busy crossing?

    python scripts/crossing_compare.py --people 48 --scenes 40

Every robot tries the same number of routes and scores them in the same way. They differ only in how they imagine
people. The two that "know" look inside the simulator. No real robot can do that: they show what there is to gain.

Seeds from 800000 are for trying things out. Seeds from 6000000 are for the final test, and are used once.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

from whatif.crossing import bother, clear_start, cross, expects_reactions, make_crossing  # noqa: E402
from whatif.planner import Score, keeps_walking, knows_everything  # noqa: E402

# how it imagines people, does it look inside the simulator, and its price for pushing someone off their way
ROBOTS = {"everyone keeps walking": (keeps_walking, False, 0.0),
          "expects reactions": (expects_reactions(watch=False), False, 0.0),
          "expects reactions, with a price": (expects_reactions(watch=False), False, 0.3),
          "expects reactions, watches": (expects_reactions(), False, 0.0),
          "knows the paths, not reactions": (knows_everything(react=False), True, 0.0),
          "knows everything": (knows_everything(), True, 0.0)}


def one(job):
    name, seed, scenes, people, tries, rounds, push = job
    rng = np.random.default_rng([seed, 1])
    start = rng.integers(4, size=scenes)
    crowd = clear_start(make_crossing(seed, scenes, people), start)
    goal = (start + rng.integers(1, 4, scenes)) % 4  # left, straight on or right
    imagine, peek, own = ROBOTS[name]
    push = own if push is None else push
    trip = cross(crowd, imagine, start, goal, seed, peek=peek, tries=tries, rounds=rounds, score=Score(push=push))
    return trip["hit"].tolist(), trip["took"].tolist(), bother(crowd, trip).tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenes", type=int, default=40)
    p.add_argument("--people", type=int, nargs="+", default=[24, 48, 72])
    p.add_argument("--robots", nargs="+", default=list(ROBOTS))
    p.add_argument("--seed", type=int, default=800_000)
    p.add_argument("--tries", type=int, default=48)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--push", type=float, help="use this price of pushing people off their way for every robot")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    each, rows = 4, []
    with ProcessPoolExecutor(args.workers) as pool:
        for people in args.people:
            todo = {n: [pool.submit(one, (n, args.seed + i, each, people, args.tries, args.rounds, args.push)) for i in range(args.scenes // each)] for n in args.robots}
            for name, parts in todo.items():
                hit, took, pushed = (np.concatenate(x) for x in zip(*(f.result() for f in parts)))
                rows.append({"people": people, "robot": name, "hit": hit.astype(int).tolist(), "took": took.tolist(), "pushed": pushed.tolist()})
                print(f"{people:3d} people  {name:31s} hit someone {hit.mean():5.1%}   {took.mean():5.1f} s   stuck {(took >= 25).mean():5.1%}   pushed people {pushed.mean():.1f} m", flush=True)
    if args.out:
        args.out.write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
