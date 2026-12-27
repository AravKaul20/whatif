"""Put chapter 2's numbers into demo/chapter2.json for the demo page, straight from the result files.

    python scripts/demo_ladder.py

A reaction score mixes two things. With b the size of the guessed changes over the size of the true ones, and
c how well their directions match (1 the same way, 0 unrelated, -1 opposite), score = 2 c b - b^2.
"""
import json
from pathlib import Path

import numpy as np

KINDS = ["turner", "slower", "hurrier", "same-sider", "curious"]


def match(score, boldness):
    return (score + boldness ** 2) / (2 * boldness)


def main():
    ladder = json.loads(Path("results/ladder.json").read_text())["random"]
    exam = {r["who"]: r for r in json.loads(Path("results/reaction_exam.json").read_text()) if r["plans"] == "random"}
    practice = {n: json.loads(Path(f"results/kinds/{n}.json").read_text()) for k in range(1, 6) for n in (f"kinds{k}_{i}" for i in range(5))}

    def group(names):
        return {"models": [exam[n]["score"] for n in names], "score": np.mean([exam[n]["score"] for n in names]),
                "boldness": np.mean([exam[n]["boldness"] for n in names]),
                "match": np.mean([match(exam[n]["score"], exam[n]["boldness"]) for n in names])}

    five = [f"kinds5_{i}" for i in range(5)]
    table = [[practice[f"kinds1_{i}"]["on"][k] for k in KINDS] + [exam[f"kinds1_{i}"]["score"]] for i in range(5)]
    table.append([np.mean([practice[n]["on"][k] for n in five]) for k in KINDS] + [np.mean([exam[n]["score"] for n in five])])
    out = {"passed": ladder["passed"], "first": group(sorted(n for n in exam if n.startswith("head_plan"))),
           "steps": [group([f"kinds{k}_{i}" for i in range(5)]) for k in range(1, 6)], "table": table}
    Path("demo/chapter2.json").write_text(json.dumps(out, indent=1, default=float))
    for k, s in enumerate(out["steps"], 1):
        print(k, *(f"{key} {s[key]:+.2f}" for key in ("score", "boldness", "match")))
    print("first", *(f"{key} {out['first'][key]:+.2f}" for key in ("score", "boldness", "match")))
    print(np.round(table, 2))


if __name__ == "__main__":
    main()
