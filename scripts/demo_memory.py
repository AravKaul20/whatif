"""Put chapter 3's numbers into demo/chapter3.json for the demo page, straight from the result files.

    python scripts/demo_memory.py
"""
import json
from pathlib import Path

import numpy as np


def main():
    practice = [json.loads(p.read_text())["mix"] for p in sorted(Path("results/memory").glob("memory_*.json"))]
    exam = json.loads(Path("results/memory_grade.json").read_text())["random"]
    names = {"0": "0 meetings", "1": "1 meetings", "2": "2 meetings", "3": "3 meetings", "stranger": "stranger's meetings"}
    out = {"passed": exam["passed"], "practice": [], "exam": []}
    for short, name in names.items():
        scores, g = [p[short] for p in practice], exam["groups"][name]
        out["practice"].append({"models": scores, "score": float(np.mean(scores))})
        out["exam"].append({"models": list(g["models"].values()), **{k: g[k] for k in ("score", "boldness", "direction")}})
    Path("demo/chapter3.json").write_text(json.dumps(out, indent=1))
    for (short, _), p, e in zip(names.items(), out["practice"], out["exam"]):
        print(f"{short:9s} practice {p['score']:+.3f}   exam {e['score']:+.3f}  size {e['boldness']:.2f}  direction {e['direction']:+.2f}")


if __name__ == "__main__":
    main()
