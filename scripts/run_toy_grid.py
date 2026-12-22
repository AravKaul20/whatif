"""Run the toy comparison: every model, several seeds. Safe to stop and restart.

    python scripts/run_toy_grid.py              # all runs, saved as they finish
    python scripts/run_toy_grid.py --seeds 1    # a quicker look
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

RUNS = {  # name: (what it sees, sees the robot's plan, how the robot drove in training)
    "dots": ("dots", True, "random"),
    "head": ("head", True, "random"),
    "body": ("body", True, "random"),
    "dots, polite robot": ("dots", True, "polite"),
    "head, polite robot": ("head", True, "polite"),
    "dots, no plan": ("dots", False, "random"),  # always scores 0 on reactions
}


def one(job):
    name, seed, steps, device = job
    import torch
    if device == "cpu":
        torch.set_num_threads(1)
    from whatif.training import grade, train
    inputs, plan, policy = RUNS[name]
    model = train(inputs, plan, policy, steps=steps, seed=seed, device=device, log=None)
    return {"run": name, "seed": seed, "steps": steps, **grade(model, device=device)}


if __name__ == "__main__":
    import torch
    from whatif.training import grade
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--workers", type=int, help="runs at once (default: 1 on a GPU, else one per core)")
    p.add_argument("--out", type=Path, default=Path("results/toy.json"))
    args = p.parse_args()

    rows = json.loads(args.out.read_text()) if args.out.exists() else []
    if not rows:
        rows.append({"run": "constant velocity", "seed": 0, "steps": 0, **grade(None)})
    done = {(r["run"], r["seed"], r["steps"]) for r in rows}
    jobs = [(n, s, args.steps, args.device) for s in range(args.seeds) for n in RUNS
            if (n, s, args.steps) not in done]
    workers = args.workers or (1 if args.device == "cuda" else os.cpu_count())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(workers) as pool:
        for row in pool.imap_unordered(one, jobs):
            rows.append(row)
            args.out.write_text(json.dumps(rows, indent=1))
            print(f"{row['run']:22s} seed {row['seed']}  path error {row['path_error_m']:.3f} m"
                  f"  reaction score {row['reaction_score']:+.2f}", flush=True)
