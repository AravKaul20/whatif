"""Chapter 2: train models that grew up with 1, 2, 3, 4 or 5 kinds of people. Safe to stop and restart.

    python scripts/train_kinds.py --part 0 --of 2 &  python scripts/train_kinds.py --part 1 --of 2

There are five models on every step of the ladder. Step k uses kinds i, i+1, ... i+k-1 (going round) for
i = 0..4, so every kind is used equally often on every step. Otherwise a step could win because it happened
to hold a useful kind. On step 5 all five models meet every kind, and only the luck of training differs.

Never touches street.py. Each model is also graded on each kind of person, in new scenes.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from whatif.model import save
from whatif.toy import KINDS
from whatif.training import grade, train

NAMES = list(KINDS)


def ladder():
    """(name, seed, kinds) of all 25 models. The order means an early stop still leaves complete rounds."""
    return [(f"kinds{k}_{i}", 100 + 10 * k + i, [NAMES[(i + j) % 5] for j in range(k)])
            for i in range(5) for k in (5, 1, 3, 2, 4)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--of", type=int, default=1)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--no-plan", type=int, default=0, help="instead, train this many step 5 models without the plan")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--models", type=Path, default=Path("runs/kinds"), help="where the models go (not in git)")
    p.add_argument("--out", type=Path, default=Path("results/kinds"))
    args = p.parse_args()
    torch.set_num_threads(4)
    args.models.mkdir(parents=True, exist_ok=True), args.out.mkdir(parents=True, exist_ok=True)
    todo = ladder()
    if args.no_plan:
        todo = [(f"no_plan_{i}", 200 + i, NAMES) for i in range(args.no_plan)]
    for name, seed, kinds in todo[args.part::args.of]:
        if (args.models / f"{name}.pt").exists():
            continue
        start = time.time()
        model = train("head", not args.no_plan, steps=args.steps, seed=seed, kinds=kinds, device=args.device, log=None)
        row = {"name": name, "seed": seed, "kinds": kinds, "steps": args.steps, "minutes": (time.time() - start) / 60,
               "mix": grade(model, device=args.device, kinds=NAMES),
               "on": {k: grade(model, device=args.device, kinds=[k])["reaction_score"] for k in NAMES}}
        (args.out / f"{name}.json").write_text(json.dumps(row, indent=1))
        save(model, args.models / f"{name}.pt")
        print(f"{name:10s} {row['minutes']:.1f} min  all kinds {row['mix']['reaction_score']:+.2f}  "
              + "  ".join(f"{k} {v:+.2f}" for k, v in row["on"].items()) + f"   <- {', '.join(kinds)}", flush=True)


if __name__ == "__main__":
    main()
