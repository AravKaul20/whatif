"""How well could anyone predict the planted reaction? No model is trained here.

    python scripts/planted_ceiling.py --plant 0.6 --graded results/planted_practice_60cm_seed0.npz

This predictor knows the planted rule exactly, but like the model it sees only the first
second. How people walk on is unknown, so for each person it tries many continuations, taken
from people at a similar speed on OTHER recording days, and averages the reaction over them.
Its reaction score is roughly the best a model could reach. It is an estimate, not a strict limit.
"""
import argparse
from pathlib import Path

import numpy as np

from whatif.planted import step_aside
from whatif.toy import HISTORY

NOW = HISTORY - 1


def turn(x, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c * x[..., 0] - s * x[..., 1], s * x[..., 0] + c * x[..., 1]], -1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenes", type=Path, default=Path("data/thor_magni.npz"))
    p.add_argument("--graded", type=Path, required=True, help="saved scores: says which scenes were graded")
    p.add_argument("--plant", type=float, default=0.6, metavar="METRES")
    p.add_argument("--scenario", default="3")
    p.add_argument("--ways", type=int, default=200, help="continuations tried per person")
    args = p.parse_args()

    f, graded = np.load(args.scenes), np.load(args.graded)
    root, robot, day, scenario = f["root"].astype(float), f["robot"].astype(float), f["day"], f["scenario"].astype(str)
    halted = robot.copy()
    halted[:, HISTORY:] = halted[:, NOW:HISTORY]
    here = scenario[graded["row"]] == args.scenario
    rng = np.random.default_rng(0)
    close = graded["row"][graded["close"] & here]
    other = graded["row"][~graded["close"] & here]
    other = rng.choice(other, min(600, len(other)), replace=False)

    walk = (root[:, NOW] - root[:, 0]) / NOW
    speed, heading = np.linalg.norm(walk, axis=-1), np.arctan2(walk[:, 1], walk[:, 0])
    futures = turn(root[:, HISTORY:] - root[:, NOW:HISTORY], -heading[:, None])  # as seen along their own heading

    def change(paths, i, n):  # how the planted reaction changes if the robot stops
        a, b = (step_aside(paths, np.repeat(r[i][None], n, 0), args.plant) for r in (robot, halted))
        return (b - a)[:, HISTORY:]

    def guess(i):
        pool = np.flatnonzero((day != day[i]) & (scenario == scenario[i]))
        if len(pool) <= 2000:  # recorded on one day only
            pool = np.flatnonzero(day != day[i])
        alike = pool[np.argsort(abs(speed[pool] - speed[i]))[:1000]]
        pick = rng.choice(alike, args.ways, replace=False)
        scale = (speed[i] / np.maximum(speed[pick], 0.05)).clip(0.5, 2)[:, None, None]
        paths = np.repeat(root[i][None], args.ways, 0)
        paths[:, HISTORY:] = root[i, NOW] + turn(futures[pick] * scale, heading[i])
        return change(paths, i, args.ways).mean(0)

    predicted, elsewhere = np.array([guess(i) for i in close]), np.array([guess(i) for i in other])
    true = np.array([change(root[i][None], i, 1)[0] for i in close])

    def score(i):
        return 1 - ((predicted[i] - true[i]) ** 2).sum() / (true[i] ** 2).sum()

    runs = f["run"][close]
    where = [np.flatnonzero(runs == r) for r in np.unique(runs)]
    luck = [score(np.concatenate([where[k] for k in rng.integers(0, len(where), len(where))])) for _ in range(2000)]
    size = [np.linalg.norm(x, axis=-1).mean() for x in (predicted, elsewhere)]
    print(f"{len(close)} close encounters, knowing the rule for a step of {args.plant} m:")
    print(f"  reaction score {score(slice(None)):.2f} (95% range {np.percentile(luck, 2.5):.2f} to {np.percentile(luck, 97.5):.2f})")
    print(f"  if the robot stops, predictions move {size[0]:.3f} m, and {size[1]:.3f} m in other scenes: {size[0] / size[1]:.1f} times")


if __name__ == "__main__":
    main()
