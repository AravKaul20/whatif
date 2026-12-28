"""Write demo/crossings.json, which the main page draws: every test crossing, and the ones where the robot bumped into someone.

    python scripts/crossing_page_data.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).parents[1]
# name on the page: (results file, the robot on the left, the robot on the right)
SETS = {
    "real": ("crossing_lifelike", "first version", "before"),
    "real-packed": ("crossing_lifelike_140", "first version", "before"),
    "distance": ("crossing_fixes", "old robot", "new robot"),
    "careful": ("crossing_timers", "old robot", "new robot"),
    "gaps": ("crossing_seekers", "old robot", "new robot"),
    "wild": ("crossing_wild", "old robot", "new robot"),
    "react-rush": ("crossing_fixes", "new robot", "new robot, no reactions"),
    "react-packed": ("crossing_fixes_140", "new robot", "new robot, no reactions"),
}


def page_data():
    out = {}
    for name, (file, *robots) in SETS.items():
        runs = {r["robot"]: r for r in json.loads((ROOT / "results" / f"{file}.json").read_text(encoding="utf-8"))}
        out[name] = {
            "n": len(runs[robots[0]]["hit"]),
            "sides": [{"bumps": [i for i, h in enumerate(runs[r]["hit"]) if h], "seconds": round(sum(runs[r]["took"]) / len(runs[r]["took"]), 2)} for r in robots],
        }
    return out


if __name__ == "__main__":
    (ROOT / "demo" / "crossings.json").write_text(json.dumps(page_data(), separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
