"""Do people respond when the robot changes course? See src/whatif/course.py and docs/EXPERIMENTS.md.

    python scripts/course_test.py --scenario 3 --out results/course_rehearsal_sc3.json
    python scripts/course_test.py --scenario 3 --look --out results/course_real_sc3.json

Without --look it never works out how people moved around their own robot. The two kinds of luck
are the same as in sideways_real.py: another recording's robot, and the same robot at another time.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sideways_real import load
from whatif.course import NOW, balanced_share, plant, turns
from whatif.sideways import robot_from_another_time, shuffle_robots
from whatif.toy import STEPS

LATER = 35  # frames. The driver check uses a turn that begins when the person's movement is nearly over
PLANTED = {"0.1 m away from the turn": (0.1, "turn"), "0.2 m away from the turn": (0.2, "turn"),
           "0.3 m away from the turn": (0.3, "turn"),
           "0.6 m away from the old course": (0.6, "place")}
KINDS = ("other recording", "other time")
s = {}


def share_ready(scenes):
    s.update(scenes)


def later_turn(track, start):
    """The same robot a little later. NaN once the recording is over."""
    frames = np.asarray(start)[:, None] + LATER + np.arange(NOW + 1)
    path = track[np.minimum(frames, len(track) - 1)]
    return np.where((frames >= len(track))[..., None], np.nan, path)


def one(job):
    kind, seed, name = job
    root = s["root"]
    if kind == "other recording":
        both = shuffle_robots(np.concatenate([s["robot"], s["later"]], 1), s["run"], seed)
        robot, later, count = both[:, :STEPS], both[:, STEPS:], None
        if name:
            root = plant(root, robot, *PLANTED[name])
    else:
        robot, later = np.full_like(s["robot"], np.nan), np.full_like(s["later"], np.nan)
        for k, (run, track) in enumerate(s["tracks"].items()):
            mine = s["run"] == run
            robot[mine], moved = robot_from_another_time(track, s["start"][mine], [seed, k])
            later[mine] = later_turn(track, moved)
        count = turns(root, s["robot"])[1]  # only people whose real robot was out of the way
    return (*balanced_share(root, robot, s["run"], count), *balanced_share(root, robot, s["run"], count, later))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/thor_magni"))
    p.add_argument("--scenario", default="3")
    p.add_argument("--luck", type=int, default=400, help="shuffles of each kind")
    p.add_argument("--tries", type=int, default=200, help="shuffles per planted reaction")
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--look", action="store_true", help="count the real thing. Only after the rule is committed")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    paths = [f for f in sorted(args.data.rglob("THOR-Magni_*.csv")) if f"_SC{args.scenario}" in f.stem]
    with ProcessPoolExecutor(args.workers) as pool:
        parts = list(pool.map(load, paths))
    scenes = {k: np.concatenate([part[0][k] for part in parts]) for k in ("root", "robot", "run", "start")}
    scenes["root"], scenes["robot"] = scenes["root"].astype(float), scenes["robot"].astype(float)
    scenes["later"] = np.concatenate([later_turn(track, part["start"]) for part, _, track in parts])
    scenes["tracks"] = {name: track for _, name, track in parts}
    s.update(scenes)

    jobs = [(kind, args.first_seed + 50_000 * i + k, None) for i, kind in enumerate(KINDS) for k in range(args.luck)]
    jobs += [("other recording", args.first_seed + 100_000 * (i + 1) + k, name)
             for i, name in enumerate(PLANTED) for k in range(args.tries)]
    with ProcessPoolExecutor(args.workers, initializer=share_ready, initargs=(scenes,)) as pool:
        result = np.array(list(pool.map(one, jobs, chunksize=10)))
    real = None
    if args.look:
        real = (*balanced_share(s["root"], s["robot"], s["run"]),
                *balanced_share(s["root"], s["robot"], s["run"], None, s["later"]))

    summary = {"scenario": args.scenario}
    for c, check in enumerate(("robot turns first", "driver check: robot turns afterwards")):
        who, _, turned, side = turns(s["root"], s["robot"], s["later"] if c else None)
        out, runs = int((who & (turned == side)).sum()), len(set(s["run"][who]))
        info = summary[check] = {"turned out": out, "turned across": int(who.sum()) - out, "recordings": runs}
        print(f"\nscenario {args.scenario}, {check}: {who.sum()} moments from {runs} recordings, "
              f"{out} turned further out and {who.sum() - out} across")
        bars = []
        for i, kind in enumerate(KINDS):
            rows = result[i * args.luck:(i + 1) * args.luck, 5 * c:5 * c + 5]
            rows = rows[np.isfinite(rows[:, 0])]
            low, bar = np.quantile(rows[:, 0], [0.05, 0.95])
            bars.append(bar)
            info[kind] = {"mean": rows[:, 0].mean(), "low": low, "bar": bar, "shares": rows[:, 0].tolist()}
            print(f"  luck, {kind:16s} {rows[:, 0].mean():.1%}, 90% of shuffles between {low:.1%} and {bar:.1%}, "
                  f"about {rows[:, 2].mean():.0f} + {rows[:, 4].mean():.0f} people")
        for i, name in enumerate(PLANTED):
            if c:
                break
            tries = result[2 * args.luck + i * args.tries:][:args.tries, 0]
            info["planted " + name] = {"mean": tries.mean(), "found": float((tries > max(bars)).mean())}
            print(f"  planted {name:31s} {tries.mean():.1%}, above both bars in {(tries > max(bars)).mean():.0%}")
        if real:
            total, a, n, b, m = real[5 * c:5 * c + 5]
            info["real"] = {"balanced": total, "turned out": a, "turned across": b}
            info["share of luck at least as high"] = [float((np.array(info[k]["shares"]) >= total).mean()) for k in KINDS]
            print(f"  REAL ROBOT: {total:.1%} ({a:.1%} of {n:.0f} out, {b:.1%} of {m:.0f} across). Luck does as well in "
                  + " and ".join(f"{x:.1%}" for x in info["share of luck at least as high"]))
    args.out.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
