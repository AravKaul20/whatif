"""Draw the toy comparison: python scripts/plot_toy.py [results/toy.json]"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from toy_limits import limits

INK, QUIET, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
path = Path(sys.argv[1] if len(sys.argv) > 1 else "results/toy.json")
rows = json.loads(path.read_text())
order = [("head", "Sees the head"), ("body", "Sees the whole body"), ("dots", "Sees only the path"),
         ("head, polite robot", "Sees the head"), ("dots, polite robot", "Sees only the path")]
best = limits()
fig, ax = plt.subplots(figsize=(8, 4.1), dpi=200)
for i, (run, label) in enumerate(order):
    vals = [r["reaction_score"] for r in rows if r["run"] == run]
    y = i + (0.7 if "polite" in run else 0)
    mean = float(np.mean(vals))
    ax.barh(y, mean, height=0.55, color=ORANGE if "polite" in run else BLUE)
    if len(vals) > 1:
        ax.plot(vals, [y] * len(vals), "o", ms=4, color=INK)
    limit = best["has to guess who noticed" if "dots" in run else "knows who noticed the robot"]
    ax.plot([limit, limit], [y - 0.33, y + 0.33], color=INK, lw=1.5)
    ax.text(max(mean, 0, *vals) + 0.015, y, f"{mean:.2f}".replace("-0.0", "\u22120.0"), va="center", color=INK, fontsize=10)
    ax.text(-0.03, y, label, va="center", ha="right", color=INK, fontsize=10)
for y, text in ((-0.62, "Trained on a robot that moves at random"), (3.08, "Trained on a driver who makes way for people")):
    ax.text(-0.03, y, text, color=QUIET, fontsize=9, va="center", ha="left",
            bbox=dict(facecolor="white", edgecolor="none", pad=2))
ax.text(best["knows who noticed the robot"] + 0.012, 0, "best possible", color=QUIET, fontsize=9, va="center")
ax.set(xlim=(-0.03, 0.9), ylim=(5.15, -0.95), yticks=[])
ax.set_xlabel("Reaction score (0 = says nobody ever reacts, 1 = perfect)", color=QUIET, fontsize=9)
ax.tick_params(colors=QUIET, labelsize=9, length=0)
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
for side in ax.spines.values():
    side.set_visible(False)
ax.set_title("Seeing the head helps predict reactions in the toy world", loc="left", color=INK, fontsize=12, x=-0.22, pad=10)
fig.subplots_adjust(left=0.21, right=0.98, top=0.9, bottom=0.12)
out = path.with_suffix(".png")
fig.savefig(out, facecolor="white")
print("saved", out)
