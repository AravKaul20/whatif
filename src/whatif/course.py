"""Do people respond to the robot changing course, or only to it being there?

Find moments when the robot's course near someone shifts to their left or right. Did they then
end up further to the other side than people who walk alike? Someone who only avoids the place
the robot was heading for does so whichever way it turns. So we count two groups, robots that
turned further out to their own side and robots that turned across to the other, and average the
two shares. Avoiding the old course then adds to one and takes the same from the other.
"""
import numpy as np

from .sideways import CLEAR, LATEST, WALKING, further_left
from .toy import DT

BEFORE, NOW = 4, 14     # the old course is measured up to frame 4, the new one up to frame 14
LOOK = slice(NOW + 10, NOW + 26)  # where people are 1 to 2.5 seconds later
NEAR = 2.0              # metres. The old or the new course would pass this close
TURN = 0.2              # metres. The course has to shift at least this far to one side of the person
AHEAD = 1.0             # seconds. The robot must not have passed already


def _speed(path, frame):
    return (path[:, frame] - path[:, frame - 4]) / (4 * DT)


def _passing(place, robot_walk, root, walk):
    """When and where would the robot be closest, if both go on like this?"""
    gap, closing = place - root[:, NOW], robot_walk - walk
    when = np.clip(-(gap * closing).sum(-1) / ((closing ** 2).sum(-1) + 1e-6), 0, LATEST)
    return when, gap + closing * when[:, None]


def turns(root, robot, later=None):
    """Who had the robot change course near them? Uses nothing the person does after frame NOW.

    Returns who counts, who can serve as comparison, the side the course moved to (+1 left, -1 right)
    and the side the robot was going to pass on before.

    later (N, 15, 2) swaps in a turn the robot makes after the person's movement is over. Nobody
    can have reacted to that one yet, so whatever shows up is the driver responding to the person.
    """
    walk = _speed(root, NOW)
    pace = np.linalg.norm(walk, axis=-1, keepdims=True)
    left = np.stack([-walk[:, 1], walk[:, 0]], -1) / np.maximum(pace, 1e-6)
    waited = (NOW - BEFORE) * DT
    old = _speed(robot, BEFORE)
    expected = robot[:, BEFORE] + old * waited
    when, miss = _passing(expected, old, root, walk)
    _, new_miss = _passing(robot[:, NOW], _speed(robot, NOW), root, walk)
    distance, new_distance = np.linalg.norm(miss, axis=-1), np.linalg.norm(new_miss, axis=-1)

    turn = robot if later is None else later
    was, now = _speed(turn, BEFORE), _speed(turn, NOW)
    shift = turn[:, NOW] + now * when[:, None] - turn[:, BEFORE] - was * (waited + when[:, None])
    shift = (shift * left).sum(-1)
    walking = pace[:, 0] > WALKING
    who = walking & (when > AHEAD) & (np.minimum(distance, new_distance) < NEAR) & (np.abs(shift) > TURN)
    compare = walking & (np.minimum(distance, new_distance) > CLEAR)
    return who, compare, np.where(shift > 0, 1, -1), np.where((miss * left).sum(-1) > 0, 1, -1)


def balanced_share(root, robot, run, count=None, later=None):
    """Which share ended up further to the side the robot did NOT turn to? Half means no response.

    Returns the balanced share, then the share and number of people for robots that turned further
    out to their own side, and the same for robots that turned across to the other.
    """
    who, compare, turned, side = turns(root, robot, later)
    if count is not None:
        who = who & count
    who, compare = np.flatnonzero(who), np.flatnonzero(compare)
    step = root[:, NOW] - root[:, NOW - 4]
    away = -turned[who] * further_left(root, step, NOW, LOOK, who, compare, run) > 0
    out = turned[who] == side[who]
    shares = [float(away[g].mean()) if g.any() else np.nan for g in (out, ~out)]
    return float(np.mean(shares)), shares[0], int(out.sum()), shares[1], int((~out).sum())


def plant(root, robot, metres, follow="turn"):
    """Everyone who had the robot change course near them steps aside, starting at frame NOW.

    follow "turn": away from the side it turned to. "place": away from where it was going to pass,
    whichever way it turned. The test should find the first and not the second.
    """
    who, _, turned, side = turns(root, robot)
    walk = _speed(root, NOW)
    left = np.stack([-walk[:, 1], walk[:, 0]], -1) / np.maximum(np.linalg.norm(walk, axis=-1, keepdims=True), 1e-6)
    away = -(turned if follow == "turn" else side) * who
    grown = 1 - np.exp(-np.maximum(np.arange(root.shape[1]) - NOW, 0) * DT / 0.5)
    return root + metres * grown[None, :, None] * (away[:, None] * left)[:, None]
