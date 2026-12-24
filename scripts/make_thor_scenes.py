"""Cut the THÖR-MAGNI recordings into one file of 4-second scenes.

    python scripts/make_thor_scenes.py              # Scenarios 3 and 4, where the robot moves
    python scripts/make_thor_scenes.py --stand-ins --out data/thor_magni_people.npz
                                                    # also people around people, from Scenarios 1 to 4
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from whatif.data import check_scenes
from whatif.thor_magni import read_run, run_to_scenes

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--data", type=Path, default=Path("data/thor_magni"))
p.add_argument("--stand-ins", action="store_true", help="let other people stand in for the robot")
p.add_argument("--out", type=Path, default=Path("data/thor_magni.npz"))
args = p.parse_args()

parts, count = [], Counter()
for path in sorted(args.data.rglob("THOR-Magni_*.csv")):
    scenario = path.stem.split("_SC")[1][0]
    if scenario not in ("1234" if args.stand_ins else "34"):
        continue
    s = run_to_scenes(read_run(path), args.stand_ins)
    if scenario in "12":  # the robot is parked here, so only the people are useful
        s = {k: v[~s["is_robot"]] for k, v in s.items()}
        if not len(s["root"]):
            continue
    for name in ("root", "body", "robot"):  # half the memory, still finer than a millimetre
        s[name] = s[name].astype(np.float32)
    moves = np.linalg.norm(s["robot"][:, -1] - s["robot"][:, 0], axis=-1) > 0.5
    count[s["day"][0], scenario, "all"] += len(moves)
    count[s["day"][0], scenario, "moving"] += int((moves & s["is_robot"]).sum())
    print(f"{path.stem[11:]:16s} {len(moves):6d} scenes", flush=True)
    parts.append(s)
if not parts:
    raise SystemExit(f"No recordings found in {args.data}")
scenes = {k: np.concatenate([s.pop(k) for s in parts]) for k in list(parts[0])}
check_scenes(scenes["root"], scenes["body"], scenes["robot"])
args.out.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(args.out, **scenes)

print("\nday     scenario  scenes  with a moving robot")
for day, scenario in sorted({k[:2] for k in count}):
    print(f"{day}  {scenario:8s}  {count[day, scenario, 'all']:6d}  {count[day, scenario, 'moving']:6d}")
print(f"saved {len(scenes['root'])} scenes to {args.out}")
