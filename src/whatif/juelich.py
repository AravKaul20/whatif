"""Read the Jülich crossing recordings (doi 10.34735/ped.2013.4). What is in them: docs/DATA.md."""
import zipfile

import numpy as np

from .toy import DT

ARM = 2.0  # half the width of the corridors, in metres


def read_run(archive, run):
    """People as {id: (times, positions)}, in seconds and metres, with the middle of the crossing at 0, 0."""
    rows = zipfile.ZipFile(archive).read(f"crossing_90_{run}.txt").decode("utf-8", "replace").splitlines()
    data = np.array([r.split()[:4] for r in rows if r and r[0] != "#"], float)
    first_day = run[0] in "abc"  # centimetres and 25 frames a second, with another origin
    times = data[:, 1] / (25 if first_day else 16)
    pos = data[:, 2:4] / (100 if first_day else 1) - ([2, 2] if first_day else [0, 1])
    return {int(i): (times[data[:, 0] == i], pos[data[:, 0] == i]) for i in np.unique(data[:, 0])}


def to_frames(tracks, fastest=4.0):
    """Everyone's place every 0.1 s, as a list of [[id, x, y], ...]. Straight lines between samples, no smoothing.

    A jump faster than anyone here runs means the camera mixed two people up, so what follows counts as a new person.
    """
    start, end = min(t[0] for t, _ in tracks.values()), max(t[-1] for t, _ in tracks.values())
    frames, new = [[] for _ in range(int(np.floor((end - start) / DT + 1e-9)) + 1)], 0
    for times, pos in tracks.values():
        order = np.argsort(times)
        times, pos = times[order] - start, pos[order]
        cut = np.flatnonzero(np.linalg.norm(np.diff(pos, axis=0), axis=1) > fastest * np.diff(times)) + 1
        for t, p in zip(np.split(times, cut), np.split(pos, cut)):
            k = np.arange(int(np.ceil(t[0] / DT - 1e-9)), int(np.floor(t[-1] / DT + 1e-9)) + 1)
            for i, x, y in zip(k, np.interp(k * DT, t, p[:, 0]), np.interp(k * DT, t, p[:, 1])):
                frames[i].append([new, round(float(x), 3), round(float(y), 3)])
            new += 1
    return frames


def how_busy(frames, view):
    """People per square metre of floor in each frame. view: the x and y the camera covers."""
    x0, x1, y0, y1 = view
    floor = lambda x, y: (np.minimum(np.abs(x), np.abs(y)) < ARM) & (x > x0) & (x < x1) & (y > y0) & (y < y1)  # noqa: E731
    grid = np.arange(-7, 7, 0.1) + 0.05
    area = floor(*np.meshgrid(grid, grid)).sum() * 0.01
    return np.array([floor(*np.array(f).T[1:]).sum() / area if f else 0.0 for f in frames])
