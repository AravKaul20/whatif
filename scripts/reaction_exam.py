"""How well do trained models predict reactions in a world they did not learn in?

    python scripts/reaction_exam.py --out results/reaction_exam_trial.json

Each street in street.py is replayed with two robot plans that share the first 2.5 seconds, and the predicted
change in each person's path is compared with the true one. It uses the same reaction score as Stage 0
(whatif.scores), the same kind of random plans and 16 imagined futures, so the two worlds can be compared.

"knows the rules" shows what is reachable. It knows this world's rules, where everyone is going and who has
noticed the robot, but not what kind of person each one is. That is more than a model can see.

Seeds from 700000 are for trying things out. Seeds from 2000000 are for the second chapter's exam, used once.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from whatif.imaginer import imagines_with
from whatif.model import load
from whatif.street import MIX, drive, make_street, straight
from whatif.toy import DT, FUTURE, HISTORY, robot_plan

AT = 25          # the frame the plans split at
NEAR = 4.0       # metres. Only people this close to the robot count


def two_plans(kind, streets, rng):
    """Two robot paths per street, the same up to frame AT."""
    go = straight(streets, AT + FUTURE + 1)
    if kind == "go or stop":
        stop = go.copy()
        stop[:, AT + 1:] = go[:, AT:AT + 1]
        return go, stop
    zero, one = np.zeros(streets), np.ones(streets)
    turned = lambda: np.concatenate([go[:, :AT + 1], robot_plan(rng, SimpleNamespace(n=streets), go[:, AT], zero, one)], 1)
    return turned(), turned()


def knows_the_rules(now, plans, rng, draws=32):
    """Average change over many guesses of what kind each person is. Shape (S, K, T, 2)."""
    total = 0
    for _ in range(draws):
        guess = now.copy()
        guess.kind = rng.choice(3, now.kind.shape, p=MIX)
        guess.push = rng.uniform(1.5, 4.0, now.push.shape)
        guess.patience = np.where(now.noticed, now.patience, now.shown + rng.exponential(0.6, now.shown.shape))
        for t in range(AT + 1, AT + FUTURE + 1):
            guess.wander[..., t] = 0.95 * guess.wander[..., t - 1] + rng.normal(0, 0.03, now.speed.shape)
        ends = []
        for path in plans:
            walk, seen = guess.copy(), []
            for t in range(AT, AT + FUTURE):
                walk.step(path[:, t], (path[:, t] - path[:, t - 1]) / DT)
                seen.append(walk.pos)
            ends.append(np.stack(seen, 2))
        total = total + (ends[1] - ends[0]) / draws
    return total


def errors(models, kind, seed, streets, people):
    """Per street: squared error and squared size of each predicted change, and the squared size of the true one."""
    rng = np.random.default_rng(seed)
    street = make_street(seed, streets, people)
    plans = two_plans(kind, streets, rng)
    now, seen, bodies = street.copy(), [], []
    for t in range(AT + 1):
        seen.append(now.pos), bodies.append(now.body())
        if t < AT:
            now.step(plans[0][:, t], (plans[0][:, t] - plans[0][:, max(t - 1, 0)]) / DT)
    past = slice(AT + 1 - HISTORY, AT + 1)
    after = [drive(street, path)[:, AT + 1:] for path in plans]
    true = (after[1] - after[0]).transpose(0, 2, 1, 3)
    near = np.linalg.norm(now.pos - plans[0][:, AT, None], axis=-1) < NEAR
    add = lambda x: ((x ** 2).sum((-1, -2)) * near).sum(1)
    guesses = {"knows the rules": knows_the_rules(now, plans, rng)}
    paths = np.stack([p[:, AT + 1:] for p in plans], 1)
    for name, model in models.items():
        made = imagines_with(model, samples=16)(now, np.stack(seen, 1)[:, past], plans[0][:, past], bodies[past])(paths).mean(0)
        guesses[name] = (made[:, 1] - made[:, 0]).transpose(0, 2, 1, 3)
    return ({name: add(guess - true) for name, guess in guesses.items()},
            {name: add(guess) for name, guess in guesses.items()}, add(true), int(near.sum()))


def score(wrong, true, draws=5000):
    """Reaction score and its 95% range from redrawing whole streets."""
    pick = np.random.default_rng(0).integers(len(true), size=(draws, len(true)))
    return [float(1 - wrong.sum() / true.sum()),
            *np.quantile(1 - wrong[pick].sum(1) / true[pick].sum(1), [0.025, 0.975]).tolist()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", type=Path, nargs="+", default=sorted(Path("runs/planner").glob("head_plan_seed*.pt")))
    p.add_argument("--streets", type=int, default=240)
    p.add_argument("--people", type=int, default=7)
    p.add_argument("--seed", type=int, default=700_000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    models = {f.stem: load(f, args.device) for f in args.models}
    rows = []
    for kind in ("random", "go or stop"):
        wrong, size, true, n = errors(models, kind, args.seed, args.streets, args.people)
        for x in (wrong, size):
            x["average of the models"] = np.mean([x[m] for m in models], 0)
        for name, w in wrong.items():
            s, lo, hi = score(w, true)
            rows.append({"plans": kind, "who": name, "score": s, "low": lo, "high": hi, "people": n,
                         "boldness": float((size[name].sum() / true.sum()) ** 0.5),
                         "wrong": w.tolist(), "true": true.tolist()})
            print(f"{kind:10s}  {name:24s}  {s:+.2f}  ({lo:+.2f} to {hi:+.2f})   boldness {rows[-1]['boldness']:.2f}   {n} people", flush=True)
    if args.out:
        args.out.write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
