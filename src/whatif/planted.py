"""Plant a reaction of known size in real recordings.

A recording never shows whether people reacted. So when a comparison finds nothing,
it could be because nobody reacted, or because the test is too weak to notice. Here
we add a reaction we know is there, and see whether the same comparison finds it.

WARNING: the reaction is made up. Finding it says something about our test, and
nothing about people.
"""
import numpy as np

from .toy import DT, HISTORY, LOOK_AHEAD

CLOSE = 1.5       # metres. The same distance as a close encounter
WALKING = 0.25    # m/s. Slower than this counts as standing
SETTLE = 0.5      # seconds to cover most of the step aside, as in the toy world


def step_aside(root, robot, metres):
    """How far each person is moved from where they really walked. Shape (N, STEPS, 2).

    While the robot is on course to pass within CLOSE in the next LOOK_AHEAD seconds,
    the person steps `metres` to the side it will not pass on. Afterwards they drift back.

    At frame t this uses the robot and the person up to frame t only. Nobody can react
    to a plan before the robot carries it out.
    """
    n, steps, _ = root.shape
    moved, side, was_near = np.zeros((n, steps, 2)), np.zeros((n, 2)), np.zeros(n, bool)
    for t in range(1, steps):
        back = max(t - 3, 0)  # over the last 0.3 s, because single frames are jumpy
        walk = (root[:, t] - root[:, back]) / ((t - back) * DT)
        gap = robot[:, t] - root[:, t]
        closing = (robot[:, t] - robot[:, back]) / ((t - back) * DT) - walk
        when = np.clip(-(gap * closing).sum(-1) / ((closing ** 2).sum(-1) + 1e-6), 0, LOOK_AHEAD)
        miss = gap + closing * when[:, None]  # where the robot will be at its closest
        near = np.linalg.norm(miss, axis=-1) < CLOSE

        # Sideways means across the walking direction. Someone standing steps straight back.
        speed = np.linalg.norm(walk, axis=-1, keepdims=True)
        left = np.stack([-walk[:, 1], walk[:, 0]], -1) / np.maximum(speed, 1e-6)
        away = np.where((left * miss).sum(-1, keepdims=True) > 0, -left, left)
        back_off = -miss / np.maximum(np.linalg.norm(miss, axis=-1, keepdims=True), 1e-6)
        choice = np.where(speed > WALKING, away, back_off)
        side = np.where((near & ~was_near)[:, None], choice, side)  # chosen once, then kept
        was_near = near

        goal = np.where(near[:, None], metres * side, 0.0)
        moved[:, t] = moved[:, t - 1] + (goal - moved[:, t - 1]) * DT / SETTLE
    return moved


def walk_straight(root):
    """The same people, but walking in a perfectly straight line at a steady speed. Shape (N, STEPS, 2).

    Everyone is where they really were at the last frame we watch, and keeps their average
    speed over that first second. Anything else they do afterwards is then the planted reaction.
    """
    now = HISTORY - 1
    step = (root[:, now] - root[:, 0]) / now
    return root[:, now, None] + step[:, None] * (np.arange(root.shape[1]) - now)[None, :, None]


def vary_plans(robot, seed):
    """Give each scene's robot a new future, picked at random. The past stays as recorded.

    A quarter carry on as recorded, a quarter stop dead, and the rest turn 30 to 90
    degrees left or right at the recorded speed. The choice ignores the person, so unlike
    a real driver these robots give nothing away about what the person will do.
    """
    rng = np.random.default_rng(seed)
    kind = rng.integers(0, 4, len(robot))  # 0 as recorded, 1 stop, 2 left, 3 right
    angle = np.radians(rng.uniform(30, 90, len(robot))) * np.select([kind == 2, kind == 3], [1, -1], 0)
    cos, sin = np.cos(angle)[:, None], np.sin(angle)[:, None]
    now = robot[:, HISTORY - 1:HISTORY]
    x, y = np.moveaxis(robot[:, HISTORY:] - now, -1, 0)
    future = now + np.stack([cos * x - sin * y, sin * x + cos * y], -1)
    future = np.where((kind == 1)[:, None, None], now, future)
    varied = robot.copy()
    turned_or_stopped = kind > 0
    varied[turned_or_stopped, HISTORY:] = future[turned_or_stopped]
    return varied
