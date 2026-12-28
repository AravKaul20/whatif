"""A second made-up world, for testing the planner. Its people follow different rules from toy.py.

A planner graded in the world its model learned from would only show that the model fits that
world. So here nearly everything is different:

    toy.py                                    here
    one person                                several, who also avoid each other
    walks straight, no destination            walks to a goal
    looks ahead to where the robot will be    is pushed away by where the robot is now
    noticed the robot from the start or never notices it at some moment, or not at all
    always turns and slows down               some step aside, some stop and wait, some carry on

The rules are a social force model (Helbing and Molnar, 1995) plus noticing and waiting.

WARNING: these people are made up too. A planner that does well here works. It says nothing
about whether it is safe around real people.
"""
from copy import deepcopy
from dataclasses import dataclass, fields

import numpy as np

from .skeleton import walking_body
from .toy import DT

RADIUS = 0.25            # metres. Half a person's width, and half the robot's
TOUCH = 2 * RADIUS       # closer than this is a collision
SEE = np.deg2rad(100)    # how far to each side someone can see
STEP_ASIDE, WAIT, CARRY_ON = 0, 1, 2
MIX = (0.5, 0.3, 0.2)    # how common each kind is
FAR = 8.0                # metres. Nobody notices a robot further away than this


@dataclass
class Street:
    """S scenes with K people each. Everything about the people is fixed at the start, so the same
    street replayed with the same robot gives the same result."""
    pos: np.ndarray        # (S, K, 2)
    vel: np.ndarray        # (S, K, 2)
    goal: np.ndarray       # (S, K, 2)
    speed: np.ndarray      # (S, K) preferred speed
    kind: np.ndarray       # (S, K) what they do about a robot they have noticed
    patience: np.ndarray   # (S, K) how much robot they can be shown before they notice it
    shown: np.ndarray      # (S, K) how much they have been shown so far
    push: np.ndarray       # (S, K) how strongly the robot pushes them away
    phase: np.ndarray      # (S, K) where in the walking cycle they are
    body_yaw: np.ndarray
    head_yaw: np.ndarray
    wander: np.ndarray     # (S, K, T) sideways wobble
    glance: np.ndarray     # (S, K, T) where the head turns when not looking at the robot
    looks: np.ndarray      # (S, K, T) is someone who noticed the robot looking at it right now?
    t: int = 0

    @property
    def noticed(self):
        return self.shown > self.patience

    def copy(self):
        return deepcopy(self)

    def repeat(self, n):
        """n copies of every scene, next to each other: scene 0 n times, then scene 1, ..."""
        return type(self)(**{f.name: np.repeat(getattr(self, f.name), n, 0) if f.name != "t" else self.t
                         for f in fields(self)})

    def pick(self, scenes):
        """Only these scenes."""
        return type(self)(**{f.name: getattr(self, f.name)[scenes] if f.name != "t" else self.t for f in fields(self)})

    def body(self):
        """The 22 joints and the face, relative to the floor under each person. Shape (S, K, 23, 3)."""
        return walking_body(self.body_yaw, self.head_yaw, self.phase, np.linalg.norm(self.vel, axis=-1))

    def step(self, robot, robot_vel, react=True):
        """Move everyone on by one frame, given where the robot is now. robot, robot_vel: (S, 2).

        react=False gives people who treat the robot as if it were not there.
        """
        k = self.pos.shape[1]
        to_goal = self.goal - self.pos
        ahead = to_goal / np.maximum(np.linalg.norm(to_goal, axis=-1, keepdims=True), 1e-6)
        gap = self.pos - robot[:, None]
        distance = np.linalg.norm(gap, axis=-1)
        bearing = _wrap(np.arctan2(-gap[..., 1], -gap[..., 0]) - self.body_yaw)
        in_view = np.abs(bearing) < SEE

        # A robot that is close, in front and coming nearer gets noticed sooner.
        nearing = ((self.vel - robot_vel[:, None]) * gap).sum(-1) < 0
        near = np.clip(1 - distance / FAR, 0, 1)
        self.shown = self.shown + DT * in_view * near * np.where(nearing, 1.0, 0.3)
        noticed = self.noticed & react

        want = self.speed[..., None] * ahead
        want = want + self.wander[..., self.t, None] * np.stack([-ahead[..., 1], ahead[..., 0]], -1)
        waiting = noticed & (self.kind == WAIT) & in_view & nearing & (distance < 3.0)
        want = np.where(waiting[..., None], 0.0, want)
        force = (want - self.vel) / 0.6

        # The robot pushes along the gap, and a little to the side it is not heading for.
        away = gap / np.maximum(distance, 1e-6)[..., None]
        course = robot_vel / np.maximum(np.linalg.norm(robot_vel, axis=-1, keepdims=True), 1e-6)
        across = away - (away * course[:, None]).sum(-1, keepdims=True) * course[:, None]
        strength = self.push * np.exp((TOUCH - distance) / 0.8) * np.where(in_view, 1.0, 0.3)
        strength = strength * noticed * (self.kind != CARRY_ON)
        force = force + strength[..., None] * (away + across)

        if k > 1:
            between = self.pos[:, :, None] - self.pos[:, None]
            apart = np.linalg.norm(between, axis=-1) + 1e3 * np.eye(k)
            shove = 2.0 * np.exp((TOUCH - apart) / 0.35) / apart
            force = force + (shove[..., None] * between).sum(2)

        self.vel = self.vel + force * DT
        pace = np.linalg.norm(self.vel, axis=-1, keepdims=True)
        self.vel = self.vel * np.minimum(1, 1.4 * self.speed[..., None] / np.maximum(pace, 1e-6))
        self.pos = self.pos + self.vel * DT

        pace = np.linalg.norm(self.vel, axis=-1)
        heading = np.where(pace > 0.15, np.arctan2(self.vel[..., 1], self.vel[..., 0]), self.body_yaw)
        self.body_yaw = _wrap(self.body_yaw + _wrap(heading - self.body_yaw) * DT / 0.3)
        looking = self.noticed & react & in_view & self.looks[..., self.t]
        want_head = self.body_yaw + np.where(looking, bearing, self.glance[..., self.t])
        self.head_yaw = _wrap(self.head_yaw + _wrap(want_head - self.head_yaw) * DT / 0.2)
        self.phase = self.phase + 2 * np.pi * 0.85 * pace * DT
        self.t += 1


def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def make_street(seed, scenes, people=3, steps=240, length=8.0, robot_speed=1.0):
    """Streets where a robot driving straight from (0, 0) to (length, 0) would meet everyone on the way."""
    rng = np.random.default_rng(seed)
    shape = (scenes, people)
    speed = rng.uniform(0.8, 1.5, shape)
    meet = np.stack([rng.uniform(2.5, length - 1.0, shape), rng.uniform(-0.6, 0.6, shape)], -1)
    heading = rng.uniform(np.deg2rad(50), np.deg2rad(310), shape)  # crossing or coming towards the robot
    along = np.stack([np.cos(heading), np.sin(heading)], -1)
    when = meet[..., 0] / robot_speed + rng.uniform(-0.6, 0.6, shape)
    pos = meet - along * (speed * when)[..., None]
    wander = np.zeros(shape + (steps,))
    for t in range(1, steps):
        wander[..., t] = 0.95 * wander[..., t - 1] + rng.normal(0, 0.03, shape)
    held = lambda x: np.repeat(x, 8, -1)[..., :steps]  # the head keeps a direction for 0.8 seconds
    blocks = shape + (steps // 8 + 1,)
    return Street(
        pos=pos, vel=along * speed[..., None], goal=meet + along * 30.0, speed=speed,
        kind=rng.choice(3, shape, p=MIX), patience=rng.exponential(0.6, shape), shown=np.zeros(shape),
        push=rng.uniform(1.5, 4.0, shape), phase=rng.uniform(0, 2 * np.pi, shape),
        body_yaw=_wrap(heading), head_yaw=_wrap(heading), wander=wander,
        glance=held(rng.normal(0, 0.35, blocks)), looks=held(rng.random(blocks) < 0.6))


def drive(street, path, react=True):
    """Replay a street with a fixed robot path (S, T, 2). Returns where everyone was: (S, T, K, 2)."""
    street, seen = street.copy(), []
    for t in range(path.shape[1]):
        seen.append(street.pos)
        before = path[:, t - 1] if t else 2 * path[:, 0] - path[:, 1]
        street.step(path[:, t], (path[:, t] - before) / DT, react)
    return np.stack(seen, 1)


def straight(scenes, steps, length=8.0, speed=1.0):
    """A robot that drives straight to its goal, stops there, and never looks at anyone."""
    x = np.minimum(np.arange(steps) * DT * speed, length)
    return np.repeat(np.stack([x, np.zeros(steps)], -1)[None], scenes, 0)
