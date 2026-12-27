"""Read THÖR-MAGNI recordings. The file format is described in docs/DATA.md."""
import csv
from dataclasses import dataclass, field

import numpy as np

from .recorded import cut_scenes, helmet_offset, resample


@dataclass
class Run:
    times: np.ndarray
    people: dict
    robot: np.ndarray
    day: str
    scenario: str
    name: str = "run"
    roles: dict = field(default_factory=dict)  # "Visitors-Group 2", "Carrier-Box", ...


def yaw_from_matrix(m):
    """Heading of the sensor's x axis. m holds R column by column: R[0,0] R[1,0] R[2,0] R[0,1] ..."""
    return np.arctan2(m[:, 1], m[:, 0])


def walk_together(a, b):
    """Do two roles mean these people move as one: the same group, or the two ends of a large object?"""
    return (a == b and "Group" in a) or ("Large Object" in a and "Large Object" in b)


def _number(cell):
    return np.nan if cell in ("", "N/A") else float(cell)


def read_run(path) -> Run:
    """One recording, in metres, radians and seconds. Missing values are NaN."""
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        rows, name, header = csv.reader(f), None, {}
        for row in rows:
            if row[0] == "FILE_ID":
                name = row[1]
            if row[0].startswith("BODY_"):
                header[row[0]] = [cell.strip() for cell in row[1:] if cell]
            if row[0] == "Frame":
                break
        where = {column: i for i, column in enumerate(row)}
        people = [c.split(" ")[0] for c in row if c.startswith("Helmet_") and c.endswith(" Centroid_X")]
        columns = ["Time", "DARKO_Robot Centroid_X", "DARKO_Robot Centroid_Y"]
        for who in people:
            columns += [f"{who} Centroid_X", f"{who} Centroid_Y"] + [f"{who} R{i}" for i in range(9)]
        take = [where[c] for c in columns]
        data = np.array([[_number(row[i]) for i in take] for row in rows])
    times = data[:, 0]
    if (np.diff(times) < 0).any():
        raise ValueError(f"{name}: time runs backwards")
    data = data[np.r_[True, np.diff(times) > 0]]  # two files repeat a couple of rows exactly
    day, scenario, _ = name.split("_")
    return Run(times=data[:, 0], robot=data[:, 1:3] / 1000, day=day, scenario=scenario[2], name=name,
               roles=dict(zip(header.get("BODY_NAMES", []), header.get("BODY_ROLES", []))),
               people={who: (data[:, k:k + 2] / 1000, yaw_from_matrix(data[:, k + 2:k + 11]))
                       for k, who in zip(range(3, data.shape[1], 11), people)})


def run_to_scenes(run, stand_ins=False):
    robot = resample(run.times, run.robot)[1]
    tracks = {}
    for who, (root, yaw) in run.people.items():
        root = resample(run.times, root)[1]
        # Resample the angle as a direction, so 179 and -179 degrees stay neighbours.
        direction = resample(run.times, np.stack([np.cos(yaw), np.sin(yaw)], -1))[1]
        yaw = np.arctan2(direction[:, 1], direction[:, 0])
        try:
            tracks[who] = root, yaw - helmet_offset(yaw, root)
        except ValueError:
            continue  # this person hardly walked, so their helmet angle is unknown
    parts = []
    for who, (root, yaw) in tracks.items():
        others = [(robot, True)]
        if stand_ins:
            # Companions walk in step, which would teach the model to follow and not to react.
            others += [(r, False) for o, (r, _) in tracks.items()
                       if o != who and not walk_together(run.roles.get(o, ""), run.roles.get(who, ""))]
        for other, is_robot in others:
            r, b, o, start = cut_scenes(root, yaw, other)
            parts.append((r, b, o, np.full(len(r), is_robot), start))
    if not parts:
        raise ValueError(f"{run.name}: nobody walked enough to use")
    root, body, other, is_robot, start = (np.concatenate(x) for x in zip(*parts))
    return dict(root=root, body=body, robot=other, is_robot=is_robot, start=start,
                day=np.full(len(root), run.day), run=np.full(len(root), run.name),
                scenario=np.full(len(root), run.scenario))
