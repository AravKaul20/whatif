"""Chapter 3: train models that remember up to three earlier meetings. Safe to stop and restart.

    python scripts/train_memory.py

Five models that differ only in luck, all raised on the five kinds of people. Never touches street.py.
Each is also graded in the practice world: with 0 to 3 meetings, and with a stranger's meetings.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from whatif.memory import grade_with_memory, train_with_memory
from whatif.model import save
from whatif.toy import KINDS

NAMES = list(KINDS)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", type=int, default=5)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save", type=Path, default=Path("runs/memory"), help="where the models go (not in git)")
    p.add_argument("--out", type=Path, default=Path("results/memory"))
    args = p.parse_args()
    torch.set_num_threads(4)
    args.save.mkdir(parents=True, exist_ok=True), args.out.mkdir(parents=True, exist_ok=True)
    for i in range(args.models):
        name, seed = f"memory_{i}", 300 + i
        if (args.save / f"{name}.pt").exists():
            continue
        start = time.time()
        log = lambda text: print(text, f"  {(time.time() - start) / 60:.1f} min", flush=True)
        model = train_with_memory(seed, kinds=NAMES, steps=args.steps, device=args.device, log=log)
        row = {"name": name, "seed": seed, "steps": args.steps, "minutes": (time.time() - start) / 60,
               "mix": grade_with_memory(model, NAMES, device=args.device),
               "on": {k: grade_with_memory(model, [k], device=args.device) for k in NAMES}}
        (args.out / f"{name}.json").write_text(json.dumps(row, indent=1))
        save(model, args.save / f"{name}.pt")
        print(f"{name} {row['minutes']:.1f} min  " + "  ".join(f"{k}: {v:+.2f}" for k, v in row["mix"].items()), flush=True)


if __name__ == "__main__":
    main()
