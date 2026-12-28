"""Chapter 3's exam: does it help to have met this person before, in a world the model did not learn in?

    python scripts/memory_exam.py --out results/memory_exam_trial.json

Everyone in street.py has met the robot on three other streets first, each time within 4 m of it when it changed
its plan. The model is asked how each person's path changes between two robot plans, remembering 0, 1, 2 or 3 of
those meetings, or three meetings that belong to someone else: anyone, someone of the same kind (step aside, wait
or carry on), or someone of another kind. The rule is in
docs/plans/chapter-3-getting-to-know-you.md.

Seeds from 700000 are for trying things out. Seeds from 4000000 are for the exam, used once.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from reaction_exam import AT, NEAR, knows_the_rules, score, two_plans  # noqa: E402

from whatif.data import Batch, to_person_frame  # noqa: E402
from whatif.imaginer import imagines_with  # noqa: E402
from whatif.memory import MEETINGS  # noqa: E402
from whatif.model import load  # noqa: E402
from whatif.street import MIX, drive, make_street  # noqa: E402
from whatif.toy import DT, FUTURE, HISTORY, STEPS  # noqa: E402

EARLIER = 12  # other streets each person walks. The first three where they come near the robot are remembered
FIRST = AT + 1 - HISTORY


def another_street(seed, who):
    """The people of the street `who`, somewhere else at another time. Still the same speed, kind, patience and push."""
    street = make_street(seed, *who.speed.shape)
    along, ratio = street.vel / street.speed[..., None], (who.speed / street.speed)[..., None]
    meet = street.goal - along * 30.0
    street.pos, street.vel = meet - (meet - street.pos) * ratio, street.vel * ratio  # they still arrive on time
    street.speed, street.kind, street.patience, street.push = (x.copy() for x in (who.speed, who.kind, who.patience, who.push))
    return street


def watch(street, path):
    """Drive the robot along a path and record STEPS frames of everyone, from FIRST on."""
    street, people, bodies = street.copy(), [], []
    for t in range(FIRST + STEPS):
        if t >= FIRST:
            people.append(street.pos), bodies.append(street.body().astype(np.float32))
        street.step(path[:, t], (path[:, t] - path[:, max(t - 1, 0)]) / DT)
    return np.stack(people, 2), np.stack(bodies, 2)  # (S, K, STEPS, ...)


def earlier_meetings(who, seed):
    """Everyone's first three meetings with the robot: root, body, robot of shape (S, K, 3, STEPS, ...), and how many."""
    s, k = who.speed.shape
    root, body = np.zeros((s, k, MEETINGS, STEPS, 2)), np.zeros((s, k, MEETINGS, STEPS, 23, 3), np.float32)
    robot, count = np.zeros((s, k, MEETINGS, STEPS, 2)), np.zeros((s, k), int)
    for day in range(1, EARLIER + 1):
        path = two_plans("random", s, np.random.default_rng([seed, day]))[0]
        people, bodies = watch(another_street(seed + day, who), path)
        near = np.linalg.norm(people[:, :, HISTORY - 1] - path[:, AT, None], axis=-1) < NEAR
        i, j = np.nonzero(near & (count < MEETINGS))
        root[i, j, count[i, j]], body[i, j, count[i, j]] = people[i, j], bodies[i, j]
        robot[i, j, count[i, j]] = path[i, FIRST:FIRST + STEPS]
        count[i, j] += 1
    return root, body, robot, count


def as_memory(root, body, robot):
    """The same meetings, each seen from the person, with one row per person."""
    rows = root.shape[0] * root.shape[1]
    flat = to_person_frame(*(x.reshape(rows * MEETINGS, *x.shape[3:]) for x in (root, body, robot)))
    return Batch(*(x.reshape(rows, MEETINGS, *x.shape[1:]) for x in (flat.root, flat.body, flat.robot)))


def someone_elses(memory, people):
    """Give each person the meetings of someone on the next street."""
    return Batch(*(x.roll(people, 0) for x in (memory.root, memory.body, memory.robot)))


def of_kind(memory, street, same, usable, rng):
    """Give each person the meetings of someone on another street who is, or is not, the same kind of person."""
    kind = street.kind.ravel()
    where, pool = np.arange(len(kind)) // street.kind.shape[1], np.flatnonzero(usable.ravel())
    pick = np.array([rng.choice(pool[((kind[pool] == kind[i]) == same) & (where[pool] != where[i])]) for i in range(len(kind))])
    return Batch(*(x[torch.as_tensor(pick)] for x in (memory.root, memory.body, memory.robot)))


def examine(models, kind, seed, streets, people, samples=16):
    """Results per street for every model and memory. models: {name: model}."""
    rng = np.random.default_rng(seed)
    street = make_street(seed, streets, people)
    plans = two_plans(kind, streets, rng)
    now, seen, bodies = street.copy(), [], []
    for t in range(AT + 1):
        seen.append(now.pos), bodies.append(now.body())
        if t < AT:
            now.step(plans[0][:, t], (plans[0][:, t] - plans[0][:, max(t - 1, 0)]) / DT)
    past = slice(FIRST, AT + 1)
    after = [drive(street, path)[:, AT + 1:] for path in plans]
    true = (after[1] - after[0]).transpose(0, 2, 1, 3)
    *meetings, count = earlier_meetings(street, seed)
    counts = (np.linalg.norm(now.pos - plans[0][:, AT, None], axis=-1) < NEAR) & (count == MEETINGS)
    add = lambda x: (x.sum((-1, -2)) * counts).sum(1)
    own = as_memory(*meetings)
    strangers = someone_elses(own, people)
    swap = np.random.default_rng([seed, 99])
    alike, unlike = (of_kind(own, street, same, count == MEETINGS, swap) for same in (True, False))
    paths = np.stack([p[:, AT + 1:] for p in plans], 1)

    guesses = [("knows the rules", None, None, knows_the_rules(now, plans, rng))]
    for name, model in models.items():
        asks = [("own", own, k) for k in range(MEETINGS + 1)] + [("stranger", strangers, MEETINGS), ("same kind", alike, MEETINGS), ("other kind", unlike, MEETINGS)]
        for whose, memory, k in asks if model.remembers else [(None, None, None)]:
            met = None if memory is None else (memory, (torch.arange(MEETINGS) < k).expand(streets * people, -1))
            made = imagines_with(model, samples, memory=met)(now, np.stack(seen, 1)[:, past], plans[0][:, past], bodies[past])(paths)
            made = made.mean(0)
            guesses.append((name, whose, k, (made[:, 1] - made[:, 0]).transpose(0, 2, 1, 3)))
    size = add(true ** 2)
    return [{"plans": kind, "who": name, "memory": whose, "meetings": k, "people": int(counts.sum()),
             "left out": int((count < MEETINGS).sum()),
             "wrong": add((g - true) ** 2).tolist(), "size": add(g ** 2).tolist(), "true": size.tolist()}
            for name, whose, k, g in guesses]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", type=Path, nargs="+",
                   default=sorted(Path("runs/memory").glob("memory_*.pt")) + sorted(Path("runs/kinds").glob("kinds5_*.pt")))
    p.add_argument("--streets", type=int, default=240)
    p.add_argument("--people", type=int, default=7)
    p.add_argument("--seed", type=int, default=700_000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    models = {f.stem: load(f, args.device) for f in args.models}
    rows = [r for kind in ("random", "go or stop") for r in examine(models, kind, args.seed, args.streets, args.people)]
    for r in rows:
        s, lo, hi = score(np.array(r["wrong"]), np.array(r["true"]))
        print(f"{r['plans']:10s}  {r['who']:16s} {r['memory'] or '':10s} {'' if r['meetings'] is None else r['meetings']}"
              f"  {s:+.2f}  ({lo:+.2f} to {hi:+.2f})   {r['people']} people", flush=True)
    if args.out:
        args.out.write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
