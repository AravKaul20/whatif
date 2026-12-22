"""Turn recordings of real people into the same scenes the toy world makes.

This file knows nothing about any particular dataset. A dataset's own loader
reads its files and calls these functions. Missing data is NaN.
"""
import numpy as np

from .skeleton import FACE_OFFSET, INDEX, N_POINTS
from .toy import DT, HISTORY, STEPS

HEAD_HEIGHT = 1.6


def resample(times, values):
    """Down to 10 frames a second, using only the past.

    Each new frame takes the latest sample at or before its time. Averaging
    around that time would be smoother, but it would mix a little of the future
    into the history, and the model would look like it can see ahead.
    """
    times, values = np.asarray(times, float), np.asarray(values, float)
    if (np.diff(times) <= 0).any():
        raise ValueError("times must increase")
    ticks = np.arange(times[0], times[-1] + 1e-9, DT)
    idx = np.searchsorted(times, ticks + 1e-9, side="right") - 1
    out = values[idx].copy()
    out[ticks - times[idx] > DT] = np.nan  # a gap in the recording stays a gap
    return ticks, out


def helmet_offset(sensor_yaw, root):
    """The fixed angle between where a head tracker points and where the face points.

    A helmet can be worn at any angle. People mostly look where they walk, so the
    typical difference while walking is that angle. Subtract it from sensor_yaw.
    """
    step = np.diff(root, axis=0) / DT
    walking = np.linalg.norm(step, axis=-1) > 0.6
    diff = sensor_yaw[1:] - np.arctan2(step[:, 1], step[:, 0])
    diff = diff[walking & np.isfinite(diff)]
    if len(diff) < 50:
        raise ValueError("fewer than 5 seconds of walking: cannot work out the helmet angle")
    return np.arctan2(np.median(np.sin(diff)), np.median(np.cos(diff)))


def cut_scenes(root, head_yaw, other, stride=5, max_distance=8.0):
    """Cut one long recording into 4-second scenes.

    root (T, 2), head_yaw (T,), other (T, 2): the robot, or another person
    standing in for it. Scenes with missing data, or with the other further than
    max_distance when the prediction starts, are dropped.
    Returns root, body, robot, and the start frame of each scene.
    """
    ok = np.isfinite(root).all(-1) & np.isfinite(head_yaw) & np.isfinite(other).all(-1)
    starts = [s for s in range(0, len(root) - STEPS + 1, stride)
              if ok[s:s + STEPS].all()
              and np.linalg.norm(root[s + HISTORY - 1] - other[s + HISTORY - 1]) <= max_distance]
    take = np.array(starts, dtype=int)[:, None] + np.arange(STEPS)
    body = np.zeros(take.shape + (N_POINTS, 3))
    yaw = head_yaw[take]
    body[..., INDEX["head"], 2] = body[..., INDEX["face"], 2] = HEAD_HEIGHT
    body[..., INDEX["face"], 0] = FACE_OFFSET * np.cos(yaw)
    body[..., INDEX["face"], 1] = FACE_OFFSET * np.sin(yaw)
    return root[take], body, other[take], np.array(starts, dtype=int)
