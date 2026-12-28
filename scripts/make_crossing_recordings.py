"""Turn the Jülich recordings into frames for scripts/crossing_real_test.js. The output stays in data/, which git ignores.

    python scripts/make_crossing_recordings.py data/juelich/2013crossing_90_trajectories_txt.zip data/juelich/test.json a_01 a_09 ...
"""
import json
import sys

import numpy as np

from whatif.juelich import how_busy, read_run, to_frames

LOW, HIGH, AHEAD, EVERY = 0.15, 0.6, 120, 20  # as busy as the three crowds on the page, over the next 12 s; a start every 2 s

if __name__ == "__main__":
    archive, out, *runs = sys.argv[1:]
    made = {}
    for run in runs:
        frames, first_day = to_frames(read_run(archive, run)), run[0] in "abc"
        busy = how_busy(frames, (-5.5, 4.2, -2.6, 2.6) if first_day else (-6, 6, -6, 6))
        level = {t: float(np.median(busy[t:t + AHEAD])) for t in range(10, len(frames) - AHEAD, EVERY)}
        starts = [t for t, b in level.items() if LOW < b < HIGH]
        # On the first day the camera saw the whole left and right corridors, but only the ends of the other two.
        sides = [[-5, 0], [3.8, 0]] if first_day else [[-5.5, 0], [0, -5.5], [5.5, 0], [0, 5.5]]
        made[run] = dict(frames=frames, starts=starts, sides=sides, busy=[round(level[t], 3) for t in starts])
        print(f"{run}: {len(frames) / 10:.0f} s, {len(starts)} starts, {np.mean(made[run]['busy'] or 0):.2f} people per square metre")
    with open(out, "w") as f:
        json.dump(made, f)
