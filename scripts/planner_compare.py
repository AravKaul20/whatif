"""Three planners on the same streets: everyone keeps walking, our model without the plan, our model with it.

    python scripts/planner_compare.py --streets 120                     # trying things out
    python scripts/planner_compare.py --predict                         # how good are its forecasts here?

Train the models first with scripts/train_for_planner.py. Everything but the imaginer is shared. Seeds from
500000 are for trying things out. Seeds from 1000000 are for the gate, and are used once.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from whatif.imaginer import imagines_with
from whatif.model import load
from whatif.planner import journey, keeps_walking
from whatif.street import drive, make_street, straight
from whatif.toy import DT, FUTURE, HISTORY


def planners(folder, seeds, device):
    out = {("keeps walking", 0): keeps_walking}
    for kind in ("no plan", "plan"):
        for seed in range(seeds):
            model = load(folder / f"head_{kind.replace(' ', '_')}_seed{seed}.pt", device)
            out[f"model, {kind}", seed] = imagines_with(model, seed=seed)
    return out


def forecasts(who, streets, people, seed):
    """Average error of the mean forecast, in metres over 3 seconds, and how well it gets a change of plan.

    That second number compares average distances. It is not the reaction score: see reaction_exam.py for that.

    The robot drives straight, or stops at the moment of the forecast.
    """
    at, error, moved, truth = 25, {}, {}, {}
    street = make_street(seed, streets, people)
    go = straight(streets, at + FUTURE + 1)
    stop = go.copy()
    stop[:, at + 1:] = go[:, at:at + 1]
    real = [drive(street, path) for path in (go, stop)]
    now = street.copy()
    seen, bodies = [], []
    for t in range(at + 1):
        seen.append(now.pos), bodies.append(now.body())
        if t < at:
            now.step(go[:, t], (go[:, t] - go[:, max(t - 1, 0)]) / DT)
    history = slice(at + 1 - HISTORY, at + 1)
    paths = np.stack([go[:, at + 1:], stop[:, at + 1:]], 1)
    near = np.linalg.norm(real[0][:, at] - go[:, at, None], axis=-1) < 4.0
    for name, imagine_from in who.items():
        mean = imagine_from(now, np.stack(seen, 1)[:, history], go[:, history], bodies[history])(paths).mean(0)
        error[name] = np.linalg.norm(mean[:, 0] - real[0][:, at + 1:], axis=-1).mean(1)[near].mean()
        true = real[1][:, at + 1:] - real[0][:, at + 1:]
        gap = np.linalg.norm(mean[:, 1] - mean[:, 0] - true, axis=-1).mean(1)[near]
        moved[name] = 1 - gap.mean() / np.linalg.norm(true, axis=-1).mean(1)[near].mean()
    return error, moved, int(near.sum())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--streets", type=int, default=120)
    p.add_argument("--people", type=int, default=7)
    p.add_argument("--seeds", type=int, default=3, help="how many trained models of each kind")
    p.add_argument("--seed", type=int, default=600_000, help="which streets")
    p.add_argument("--batch", type=int, default=60, help="streets driven at once")
    p.add_argument("--predict", action="store_true", help="only grade the forecasts")
    p.add_argument("--models", type=Path, default=Path("runs/planner"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    who = planners(args.models, args.seeds, args.device)
    if args.predict:
        error, moved, n = forecasts(who, args.streets, args.people, args.seed)
        for name in who:
            print(f"{name[0]:16s} {name[1]}  forecast error {error[name]:.3f} m   distance score {moved[name]:+.3f}   ({n} people within 4 m)")
        return
    rows = []
    for (name, model), imagine_from in who.items():
        start, parts = time.time(), []
        for k in range(0, args.streets, args.batch):
            street = make_street(args.seed + k // args.batch, args.batch, args.people)
            parts.append(journey(street, imagine_from, args.seed + k // args.batch))
        hit, took, closest = (np.concatenate(x) for x in zip(*parts))
        rows.append({"planner": name, "model": model, "streets": len(hit), "collisions": hit.mean(), "seconds": took.mean(),
                     "never arrived": float((took >= 20).mean()), "crash": hit.astype(int).tolist(), "took": took.tolist()})
        print(f"{name:16s} {model}  collisions {hit.mean():6.1%}   {took.mean():5.2f} s   never arrived {(took >= 20).mean():.1%}"
              f"   closest (median) {np.median(closest):.2f} m   [{time.time() - start:.0f} s to run]", flush=True)
        if args.out:
            args.out.write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
