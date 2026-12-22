"""Train one model on the toy world and print its grades.

    python scripts/train_toy.py --inputs body
    python scripts/train_toy.py --inputs dots --no-plan --steps 300
"""
import argparse
import json
from pathlib import Path

import torch

from whatif.skeleton import VISIBLE
from whatif.training import grade, train

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--inputs", choices=list(VISIBLE), default="body")
p.add_argument("--no-plan", action="store_true", help="hide the robot's plan from the model")
p.add_argument("--policy", choices=["random", "polite"], default="random",
               help="how the robot drove in the TRAINING scenes")
p.add_argument("--steps", type=int, default=1500)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--save", type=Path, help="where to write the trained model")
args = p.parse_args()

model = train(args.inputs, not args.no_plan, args.policy, steps=args.steps,
              seed=args.seed, device=args.device)
print(json.dumps(grade(model, device=args.device), indent=2))
if args.save:
    args.save.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config, "weights": model.state_dict()}, args.save)
