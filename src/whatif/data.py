"""Turn raw scenes into model inputs.

Every dataset, toy or real, must arrive in the same shape:
    root  (N, 40, 2)      person's floor position
    body  (N, 40, 23, 3)  body points relative to that floor position
    robot (N, 40, 2)      robot's floor position
at 10 frames a second: 10 frames of history, then 30 of future.
"""
from dataclasses import dataclass

import numpy as np
import torch

from .skeleton import INDEX, N_POINTS
from .toy import HISTORY, STEPS


@dataclass
class Batch:
    root: torch.Tensor
    body: torch.Tensor
    robot: torch.Tensor

    def __len__(self):
        return len(self.root)

    def __getitem__(self, idx):
        return Batch(self.root[idx], self.body[idx], self.robot[idx])

    def to(self, device):
        return Batch(self.root.to(device), self.body.to(device), self.robot.to(device))

    @property
    def future_path(self):
        return self.root[:, HISTORY:]

    @property
    def future_body(self):
        return self.body[:, HISTORY:]


def check_scenes(root, body, robot):
    """Fail early with a clear message. Run this on every new dataset."""
    n = len(root)
    for name, arr, shape in (("root", root, (n, STEPS, 2)),
                             ("body", body, (n, STEPS, N_POINTS, 3)),
                             ("robot", robot, (n, STEPS, 2))):
        if arr.shape != shape:
            raise ValueError(f"{name}: expected {shape}, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"{name}: contains missing or infinite values")
    step = np.linalg.norm(np.diff(root, axis=1), axis=-1).max()
    if step > 1.0:
        raise ValueError(f"root: someone moves {step:.2f} m in 0.1 s. Check units and frame rate")


def person_turn(root, robot):
    """Where each person is at the last history frame, and the turn that points their path along +x."""
    now = root[:, HISTORY - 1]
    direction = now - root[:, HISTORY - 6]
    still = np.linalg.norm(direction, axis=-1) < 0.05  # standing: face the robot instead
    direction = np.where(still[:, None], robot[:, HISTORY - 1] - now, direction)
    yaw = np.arctan2(direction[:, 1], direction[:, 0])
    c, s = np.cos(-yaw), np.sin(-yaw)
    return now, np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)  # (N, 2, 2)


def to_person_frame(root, body, robot) -> Batch:
    """Put the person at the origin, walking along +x, at the last history frame.

    The rotation uses the PATH only. If it used the shoulders, the "dots" model
    would learn about the body through the back door.
    """
    check_scenes(root, body, robot)
    now, turn = person_turn(root, robot)
    root = np.einsum("nij,ntj->nti", turn, root - now[:, None])
    robot = np.einsum("nij,ntj->nti", turn, robot - now[:, None])
    body = body.copy()
    body[..., :2] = np.einsum("nij,ntkj->ntki", turn, body[..., :2])
    return Batch(*(torch.as_tensor(a, dtype=torch.float32) for a in (root, body, robot)))


def robot_stops(batch: Batch) -> Batch:
    """The same scenes, but the robot halts the moment the prediction starts."""
    robot = batch.robot.clone()
    robot[:, HISTORY:] = robot[:, HISTORY - 1:HISTORY]
    return Batch(batch.root, batch.body, robot)


def ever_sees_robot(batch: Batch, half_angle_deg=100.0) -> torch.Tensor:
    """Does the robot come into view at any point in the scene? Shape (N,).

    For grading only: it looks at the whole scene, including the future.
    """
    facing = (batch.body[:, :, INDEX["face"]] - batch.body[:, :, INDEX["head"]])[..., :2]
    gap = batch.robot - batch.root
    cos = torch.nn.functional.cosine_similarity(facing, gap, dim=-1)
    return (cos > np.cos(np.deg2rad(half_angle_deg))).any(1)
