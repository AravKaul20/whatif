"""Train and save the models the planner will use. Safe to stop and restart: finished models are skipped.

    python scripts/train_for_planner.py --seeds 1 --only plan   # time one first
    python scripts/train_for_planner.py                         # all six

They learn from the toy world only, with the Stage 0 settings, and never see street.py. The model sees the
head, which did best in Stage 0. Half are trained with the robot's plan and half without it.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from whatif.model import save
from whatif.training import grade, train

KINDS = {"plan": True, "no plan": False}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--only", choices=KINDS, help="train just this kind")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--models", type=Path, default=Path("runs/planner"), help="where the models go (not in git)")
    p.add_argument("--out", type=Path, default=Path("results/planner_models.json"))
    args = p.parse_args()
    args.models.mkdir(parents=True, exist_ok=True)
    rows = json.loads(args.out.read_text()) if args.out.exists() else []
    for seed in range(args.seeds):
        for kind, use_plan in KINDS.items():
            path = args.models / f"head_{kind.replace(' ', '_')}_seed{seed}.pt"
            if path.exists() or args.only not in (None, kind):
                continue
            start = time.time()
            model = train("head", use_plan, "random", steps=args.steps, seed=seed, device=args.device, log=None)
            row = {"kind": kind, "seed": seed, "steps": args.steps, "minutes": (time.time() - start) / 60,
                   **grade(model, device=args.device)}
            rows.append(row)
            args.out.write_text(json.dumps(rows, indent=1))
            save(model, path)
            print(f"{kind:8s} seed {seed}  {row['minutes']:.1f} min  path error {row['path_error_m']:.3f} m  "
                  f"reaction score {row['reaction_score']:+.2f}", flush=True)


if __name__ == "__main__":
    main()
