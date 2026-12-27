"""Do people move aside for the real robot? See src/whatif/sideways.py and docs/EXPERIMENTS.md.

    python scripts/sideways_real.py --scenario 3 --out results/sideways_rehearsal_sc3.json
    python scripts/sideways_real.py --scenario 3 --look --out results/sideways_real_sc3.json

Without --look it never works out how people moved around their own robot. It then only shows
how many people there are, what luck looks like, and which planted reactions we would find.

Two kinds of luck, because nobody can have reacted to either robot:
  other recording  every recording gets the robot of another one
  other time       the recording keeps its own robot, but from at least 15 seconds earlier or later.
                   Only people whose real robot was out of the way are counted
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from whatif.planted import step_aside
from whatif.recorded import resample
from whatif.sideways import away_share, encounters, not_steered, robot_from_another_time, shuffle_robots
from whatif.thor_magni import read_run, run_to_scenes

GROUPS = ["everyone", "robot not being steered"]
s = {}


def load(path):
    """All scenes of one recording, plus where its robot was the whole time."""
    run = read_run(path)
    scenes = run_to_scenes(run)
    return {k: scenes[k] for k in ("root", "robot", "run", "start")}, run.name, resample(run.times, run.robot)[1]


def share_ready(scenes):
    s.update(scenes)


def both_groups(root, robot, steady, count=None):
    out = []
    for only in (np.ones(len(root), bool), steady):
        only = only if count is None else only & count
        enough = (encounters(root, robot)[0] & only).any()
        out.append(away_share(root, robot, s["run"], only) if enough else (np.nan, 0))
    return out


def one(job):
    kind, seed, metres = job
    root, steady = s["root"], s["steady"]
    if kind == "other recording":
        robot = shuffle_robots(s["robot"], s["run"], seed)
        steady = shuffle_robots(steady, s["run"], seed)  # the same seed gives the same robots
        if metres:
            root = root + step_aside(root, robot, metres)
        return both_groups(root, robot, steady)
    robot, steady = np.full_like(s["robot"], np.nan), np.zeros(len(root), bool)
    for k, (name, track) in enumerate(s["tracks"].items()):
        mine = s["run"] == name
        robot[mine], moved = robot_from_another_time(track, s["start"][mine], [seed, k])
        steady[mine] = not_steered(track, moved)
    out_of_the_way = encounters(root, s["robot"])[1]
    return both_groups(root, robot, steady, out_of_the_way)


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
    scenes["tracks"] = {name: track for _, name, track in parts}
    scenes["steady"] = np.concatenate([not_steered(track, part["start"]) for part, _, track in parts])
    s.update(scenes)
    who = encounters(s["root"], s["robot"])[0]
    summary = {"scenario": args.scenario, "groups": {}}
    print(f"scenario {args.scenario}: {len(s['root'])} scenes, {len(paths)} recordings")

    jobs = [("other recording", args.first_seed + k, 0.0) for k in range(args.luck)]
    jobs += [("other time", args.first_seed + 50_000 + k, 0.0) for k in range(args.luck)]
    steps = (0.3, 0.6)
    jobs += [("other recording", args.first_seed + 100_000 * (i + 1) + k, metres)
             for i, metres in enumerate(steps) for k in range(args.tries)]
    with ProcessPoolExecutor(args.workers, initializer=share_ready, initargs=(scenes,)) as pool:
        result = np.array(list(pool.map(one, jobs, chunksize=10)))  # (job, group, share and people)
    real = both_groups(s["root"], s["robot"], s["steady"]) if args.look else None

    for g, group in enumerate(GROUPS):
        mine = who & (s["steady"] if g else True)
        info = summary["groups"][group] = {"people": int(mine.sum()), "recordings": len(set(s["run"][mine]))}
        print(f"\n{group}: {info['people']} moments from {info['recordings']} recordings")
        bars = []
        for i, kind in enumerate(("other recording", "other time")):
            luck = result[i * args.luck:(i + 1) * args.luck, g]
            luck = luck[np.isfinite(luck[:, 0])]
            bars.append(np.quantile(luck[:, 0], 0.95))
            info[kind] = {"mean": luck[:, 0].mean(), "bar": bars[-1], "low": np.quantile(luck[:, 0], 0.05),
                          "people": luck[:, 1].mean(), "shares": luck[:, 0].tolist()}
            print(f"  luck, {kind:16s} {luck[:, 0].mean():.1%}, 90% of shuffles between "
                  f"{info[kind]['low']:.1%} and {bars[-1]:.1%}, about {luck[:, 1].mean():.0f} people")
        for i, metres in enumerate(steps):
            tries = result[2 * args.luck + i * args.tries:][:args.tries, g, 0]
            info[f"planted {metres} m"] = {"mean": np.nanmean(tries), "found": float((tries > max(bars)).mean())}
            print(f"  planted {metres} m: {np.nanmean(tries):.1%}, above both bars in {(tries > max(bars)).mean():.0%}")
        if args.look:
            info["real"] = real[g][0]
            above = [float((np.array(info[k]["shares"]) >= real[g][0]).mean()) for k in ("other recording", "other time")]
            info["share of luck at least as high"] = above
            print(f"  REAL ROBOT: {real[g][0]:.1%} of {real[g][1]:.0f} end up further away. "
                  f"Luck does as well in {above[0]:.1%} and {above[1]:.1%} of shuffles")
    args.out.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
