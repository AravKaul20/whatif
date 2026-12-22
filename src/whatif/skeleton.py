"""The body: 22 SMPL joints plus one extra "face" point.

Why the extra point: the 22 joint positions do not show which way a head is
turned, because turning your head does not move the head joint. The face point
sits just in front of the head, so head direction becomes visible.

Axes: x forward, y left, z up. Units: metres.
"""
import numpy as np

JOINTS = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "face",
]
N_POINTS = len(JOINTS)
INDEX = {name: i for i, name in enumerate(JOINTS)}
FACE_OFFSET = 0.12  # metres in front of the head joint

# Which points each kind of model is allowed to see. The path is always visible.
VISIBLE = {
    "dots": [],
    "head": ["head", "face"],
    "legs": [n for n in JOINTS if any(k in n for k in ("hip", "knee", "ankle", "foot"))],
    "body": list(JOINTS),
}


def visible_mask(inputs: str) -> np.ndarray:
    """1.0 for points the model may see, 0.0 for hidden ones."""
    mask = np.zeros(N_POINTS, dtype=np.float32)
    mask[[INDEX[n] for n in VISIBLE[inputs]]] = 1.0
    return mask


_REST = {
    "pelvis": (0, 0, .95), "spine1": (0, 0, 1.05), "spine2": (0, 0, 1.18),
    "spine3": (0, 0, 1.30), "neck": (0, 0, 1.48), "head": (0, 0, 1.58),
    "left_collar": (0, .07, 1.42), "left_shoulder": (0, .19, 1.42),
    "left_hip": (0, .09, .90),
}


def walking_body(body_yaw, head_yaw, phase, speed):
    """Points relative to the spot on the floor under the pelvis.

    All inputs share one shape S; the result has shape S + (23, 3).
    This is a simple walking animation, not a biomechanical model.
    """
    body_yaw, head_yaw, phase, speed = np.broadcast_arrays(body_yaw, head_yaw, phase, speed)
    pts = np.zeros(phase.shape + (N_POINTS, 3))
    for name, xyz in _REST.items():
        pts[..., INDEX[name], :] = xyz
        if name.startswith("left_"):
            pts[..., INDEX["right_" + name[5:]], :] = (xyz[0], -xyz[1], xyz[2])

    swing = np.clip(speed, 0, 1.6) * 0.38  # bigger steps at higher speed
    for side, sign, offset in (("left", 1, 0.0), ("right", -1, np.pi)):
        s, c = np.sin(phase + offset), np.cos(phase + offset)
        lift = np.clip(c, 0, None) * swing
        pts[..., INDEX[side + "_knee"], :] = np.stack(
            [0.5 * swing * s + 0.15 * lift, np.full_like(s, sign * .09), .50 + 0.1 * lift], -1)
        pts[..., INDEX[side + "_ankle"], :] = np.stack(
            [swing * s, np.full_like(s, sign * .09), .09 + 0.25 * lift], -1)
        pts[..., INDEX[side + "_foot"], :] = np.stack(
            [swing * s + .13, np.full_like(s, sign * .09), .03 + 0.25 * lift], -1)
        # Arms swing opposite to the leg on the same side.
        pts[..., INDEX[side + "_elbow"], :] = np.stack(
            [-0.35 * swing * s, np.full_like(s, sign * .22), np.full_like(s, 1.15)], -1)
        pts[..., INDEX[side + "_wrist"], :] = np.stack(
            [-0.75 * swing * s + .05, np.full_like(s, sign * .22), np.full_like(s, .92)], -1)

    cos, sin = np.cos(body_yaw)[..., None], np.sin(body_yaw)[..., None]
    x, y = pts[..., 0].copy(), pts[..., 1].copy()
    pts[..., 0], pts[..., 1] = cos * x - sin * y, sin * x + cos * y

    pts[..., INDEX["face"], :] = pts[..., INDEX["head"], :]
    pts[..., INDEX["face"], 0] += FACE_OFFSET * np.cos(head_yaw)
    pts[..., INDEX["face"], 1] += FACE_OFFSET * np.sin(head_yaw)
    return pts
