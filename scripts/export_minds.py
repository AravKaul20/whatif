"""Write trained models in a form the browser can read (demo/mind.js).

    python scripts/export_minds.py one=runs/kinds/kinds1_0.pt five=runs/kinds/kinds5_0.pt
"""
import json
import sys
from pathlib import Path

import numpy as np

from whatif.model import load


def export(models, folder):
    folder.mkdir(parents=True, exist_ok=True)
    info = {}
    for name, model in models.items():
        parts = {k: v.cpu().numpy().astype("<f4").ravel() for k, v in model.state_dict().items() if k not in ("visible", "causal")}
        np.concatenate(list(parts.values())).tofile(folder / f"{name}.bin")
        info[name] = {"use_plan": model.use_plan, "remembers": model.remembers, "parts": [[k, len(v)] for k, v in parts.items()]}
    (folder / "minds.json").write_text(json.dumps(info))


if __name__ == "__main__":
    export({a.split("=")[0]: load(a.split("=")[1]) for a in sys.argv[1:]}, Path("demo/minds"))
