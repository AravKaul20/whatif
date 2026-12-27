"""Film three robots on the same streets, for the demo page.

    python scripts/film.py --out demo/streets.json

Uses practice streets, never the gate's. Out of --streets of them it keeps the first few where any robot
hits someone and the first few where none does, so crashes are far more common in the demo than in the results.
The planner is not changed: the street is only watched while journey() drives through it.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from whatif.imaginer import imagines_with
from whatif.model import load
from whatif.planner import journey, keeps_walking, knows_everything
from whatif.street import TOUCH, Street, make_street
from whatif.toy import DT, FUTURE

SHOWN = np.arange(4, FUTURE, 5)  # which imagined frames to keep: every half second


class Watched(Street):
    """A street that writes down every frame. Only the real street is one of these, never the imagined copies."""
    reel = None

    def step(self, robot, robot_vel, react=True):
        if react:
            self.reel.append((self.pos.copy(), robot.copy(), self.body_yaw.copy(), self.head_yaw.copy(), self.noticed.copy()))
        super().step(robot, robot_vel, react)


def film(seed, scenes, people, imagine_from, futures=4):
    """Drive the streets. Returns the reel, the results, and what the robot imagined each time it planned.

    thoughts: a list of (frame, which scenes, imagined people (scenes, futures, frames, people, 2)).
    """
    plain = make_street(seed, scenes, people)
    street, reel, thoughts = Watched(**vars(plain)), [], []
    Watched.reel = reel

    def watch(now, seen, robot, bodies):
        imagine, frame, latest = imagine_from(now, seen, robot, bodies), len(reel), []
        # Scenes where the robot has arrived are left out, so find out which ones these are.
        before = seen[:, -2, 0]
        which = np.array([int(np.flatnonzero((reel[-1][0][:, 0] == b).all(-1))[0]) for b in before])
        thoughts.append((frame, which, latest))

        def imagine_and_note(paths):
            out = imagine(paths)
            latest[:] = [out[:futures, :, 0][:, :, SHOWN].swapaxes(0, 1).copy()]  # try 0 is the best plan so far
            return out
        return imagine_and_note

    hit, took, closest = journey(street, watch, seed)
    return reel, (hit, took, closest), [(f, w, l[0]) for f, w, l in thoughts]


def cm(x):
    return np.round(np.asarray(x) * 100).astype(int).tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--streets", type=int, default=60)
    p.add_argument("--people", type=int, default=7)
    p.add_argument("--seed", type=int, default=600_000)
    p.add_argument("--crashes", type=int, default=6)
    p.add_argument("--clean", type=int, default=6)
    p.add_argument("--model", type=Path, default=Path("runs/planner/head_plan_seed0.pt"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("demo/streets.json"))
    args = p.parse_args()
    if args.seed >= 1_000_000:
        p.error("those streets are for the gate")
    who = {"walks": keeps_walking, "model": imagines_with(load(args.model, args.device), seed=0), "knows": knows_everything()}
    films = {name: film(args.seed, args.streets, args.people, f) for name, f in who.items()}
    crashed = np.any([f[1][0] for f in films.values()], 0)
    keep = sorted([*np.flatnonzero(crashed)[:args.crashes], *np.flatnonzero(~crashed)[:args.clean]])
    streets = []
    for s in keep:
        one = {"street": int(s)}
        for name, (reel, (hit, took, closest), thoughts) in films.items():
            end = min(len(reel), round(took[s] / DT) + 1)
            gaps = [np.linalg.norm(r[0][s] - r[1][s], axis=-1).min() for r in reel[:end]]
            first = next((t for t, g in enumerate(gaps) if g < TOUCH), None)
            assert (first is not None) == bool(hit[s])
            one[name] = {
                "took": round(float(took[s]), 1), "hit": first, "closest": round(float(closest[s]), 2),
                "robot": cm([r[1][s] for r in reel[:end]]), "people": cm([r[0][s] for r in reel[:end]]),
                "head": np.round([r[3][s] for r in reel[:end]], 1).tolist(),
                "noticed": [[int(n) for n in r[4][s]] for r in reel[:end]],
                "thoughts": [[f, cm(l[list(w).index(s)])] for f, w, l in thoughts if s in w]}
        streets.append(one)
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps({"dt": DT, "touch": TOUCH, "from": args.streets, "crashes": {n: int(f[1][0].sum()) for n, f in films.items()},
                                    "streets": streets}, separators=(",", ":")))
    print(f"kept {len(streets)} of {args.streets} streets, {args.out.stat().st_size / 1e6:.1f} MB")
    for name, (_, (hit, took, _), _) in films.items():
        print(f"{name:6s} collisions on {hit.sum()} of {args.streets}, {took.mean():.2f} s")


if __name__ == "__main__":
    main()
