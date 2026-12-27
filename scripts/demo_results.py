"""Put the numbers the demo page shows into demo/results.json, straight from the result files.

    python scripts/demo_results.py results/planner_gate.json results/planner_gate_margins.json
"""
import json
import sys
from pathlib import Path

import numpy as np

from planner_gate import as_careful, difference

rows, margins = (json.load(open(f)) for f in sys.argv[1:3])
of = {}
for name, key in (("keeps walking", "walks"), ("model, plan", "plan"), ("model, no plan", "no_plan")):
    each = [r for r in rows if r["planner"] == name]
    of[key] = [np.mean([r[k] for r in each], 0) for k in ("crash", "took")]
out = {"streets": len(rows[0]["crash"]),
       "planners": {k: {"collisions": 100 * c.mean(), "seconds": t.mean()} for k, (c, t) in of.items()},
       "caution": [{"margin": m["margin"], "collisions": 100 * m["collisions"], "seconds": m["seconds"]} for m in margins]}
for key in ("plan", "no_plan"):
    crash, took = of[key]
    other = as_careful(took, margins)
    out["planners"][key] |= {
        "fewer": [100 * x for x in difference(crash, of["walks"][0])], "slower": list(difference(took, of["walks"][1])),
        "as_careful": other and other["margin"], "than_careful": other and [100 * x for x in difference(crash, other["crash"])]}
Path("demo/results.json").write_text(json.dumps(out, indent=1, default=float))
