"""The planner: try many robot paths, imagine what people do for each, keep the best, repeat (CEM).

It is handed a function that imagines people, so every planner in a comparison shares everything
else: the same paths to choose from, the same scoring, the same number of tries.

    imagine(paths) -> (futures, scenes, tries, frames, people, 2)

paths is (scenes, tries, frames, 2). Frame 0 is one step from now.
"""
from dataclasses import dataclass

import numpy as np

from .street import TOUCH
from .toy import DT, FUTURE, HISTORY

KNOTS = 6                       # the robot picks a new speed and turn every half second, for 3 seconds
TOP_SPEED = 1.2                 # m/s
TOP_TURN = np.deg2rad(90)       # per second
SPEED_UP = 2.0                  # m/s per second
ARRIVED = 0.5                   # metres from the goal


@dataclass
class Score:
    """What makes a path good. Lower is better, in metres of progress."""
    hit: float = 10.0           # a certain collision is as bad as losing this much progress
    close: float = 1.0          # per second spent nearly touching. Fades to nothing at 0.5 m of free space
    disagree: float = 0.0       # how much the futures disagree about the closeness
    margin: float = 0.1         # metres of free space below which the planner counts a collision
    push: float = 0.0           # per metre that it expects to move someone off their way, added up over people


def roll(pos, yaw, speed, actions):
    """Where the robot goes. actions (..., KNOTS, 2): wanted speed and turn rate. Returns path, yaw, speed."""
    out, yaws, speeds = [], [], []
    for t in range(FUTURE):
        want = actions[..., t * KNOTS // FUTURE, :]
        speed = speed + np.clip(want[..., 0] - speed, -SPEED_UP * DT, SPEED_UP * DT)
        yaw = yaw + want[..., 1] * DT
        pos = pos + (speed * DT)[..., None] * np.stack([np.cos(yaw), np.sin(yaw)], -1)
        out.append(pos), yaws.append(yaw), speeds.append(speed)
    return np.stack(out, -2), np.stack(yaws, -1), np.stack(speeds, -1)


def cost(paths, people, goal, score, alone=None):
    """paths (S, N, T, 2), people (M, S, N, T, K, 2), goal (S, 2). Returns (S, N).

    alone: where people would go without the robot, the same shape as people. Only needed for score.push.
    """
    left = np.linalg.norm(paths - goal[:, None, None], axis=-1)
    there = np.logical_or.accumulate(left < ARRIVED, -1)  # after that nothing counts, as in journey()
    left = np.where(there, 0.0, left)
    slow = left[..., -1] + 0.2 * left.mean(-1)  # end near the goal, and prefer getting there early
    gap = np.linalg.norm(people - paths[None, ..., None, :], axis=-1).min(-1)  # to the nearest person
    gap = np.where(there, np.inf, gap)
    hit = (gap < TOUCH + score.margin).any(-1).mean(0)
    near = (np.clip((TOUCH + score.margin + 0.4 - gap) / 0.5, 0, 1) ** 2).sum(-1) * DT
    pushed = 0 if alone is None else np.linalg.norm(people - alone, axis=-1).max(-2).sum(-1).mean(0)
    return slow + score.hit * hit + score.close * near.mean(0) + score.disagree * near.std(0) + score.push * pushed


def plan(pos, yaw, speed, goal, imagine, rng, score=Score(), start=None, tries=64, keep=8, rounds=4,
         rolls=None, alone=None):
    """Best actions for every scene, shape (S, KNOTS, 2). start: last time's answer, moved up.

    alone: a second imaginer, for where people would go without the robot. Only needed for score.push.
    rolls=(n, which): roll dice for n scenes and use these ones, so leaving scenes out changes nothing for the rest.
    """
    scenes = len(pos)
    bearing = np.arctan2(*(goal - pos).T[::-1]) - yaw
    toward = np.clip(((bearing + np.pi) % (2 * np.pi) - np.pi) / 0.5, -TOP_TURN, TOP_TURN)
    straight_on = np.zeros((scenes, KNOTS, 2))
    straight_on[..., 0], straight_on[:, 0, 1] = TOP_SPEED, toward
    middle = straight_on if start is None else start
    spread = np.broadcast_to([0.5, 0.8], middle.shape)
    best, best_cost = middle, np.full(scenes, np.inf)
    lanes = np.arange(scenes)[:, None]
    total, which = rolls or (scenes, slice(None))
    for _ in range(rounds):
        actions = middle[:, None] + spread[:, None] * rng.normal(size=(total, tries, KNOTS, 2))[which]
        actions[:, 0], actions[:, 1] = best, straight_on  # never forget these two
        actions[:, 2] = straight_on * [0, 0]              # nor standing still
        actions = np.clip(actions, [0, -TOP_TURN], [TOP_SPEED, TOP_TURN])
        paths = roll(pos[:, None].repeat(tries, 1), yaw[:, None].repeat(tries, 1),
                     speed[:, None].repeat(tries, 1), actions)[0]
        price = cost(paths, imagine(paths), goal, score, alone and alone(paths))
        order = np.argsort(price, 1)
        elite = actions[lanes, order[:, :keep]]
        middle, spread = elite.mean(1), elite.std(1) + 0.05
        better = price[lanes[:, 0], order[:, 0]] < best_cost
        best = np.where(better[:, None, None], elite[:, 0], best)
        best_cost = np.minimum(best_cost, price[lanes[:, 0], order[:, 0]])
    return best


# Ways of imagining people. Each gets the street at this moment and what was seen up to and including now:
# people (S, T, K, 2), robot (S, T, 2), bodies (a list of T, each (S, K, 23, 3)).

def keeps_walking(street, people, robot, bodies):
    """Everyone goes on exactly as they were."""
    velocity = (people[:, -1] - people[:, -4]) / (3 * DT)
    ahead = np.arange(1, FUTURE + 1)[None, :, None, None] * DT
    future = people[:, -1][:, None] + velocity[:, None] * ahead
    return lambda paths: np.broadcast_to(future[:, None], paths.shape[:3] + future.shape[2:])[None]


def knows_everything(react=True):
    """Not a real planner: it looks inside the simulator, to show the best any model could do.

    react=False knows where everyone is going, but not that the robot changes it.
    """
    def imagine_from(street, people, robot, bodies):
        def imagine(paths):
            scenes, tries, frames = paths.shape[:3]
            many = tries if react else 1  # without reactions, every path gives the same people
            copy, out = street.repeat(many), []
            before, now = robot[:, -2].repeat(many, 0), robot[:, -1].repeat(many, 0)
            for t in range(frames):
                copy.step(now, (now - before) / DT, react)
                out.append(copy.pos)
                before, now = now, paths[:, :many, t].reshape(-1, 2)
            out = np.stack(out, 1).reshape(scenes, many, frames, -1, 2)
            return np.broadcast_to(out, (scenes, tries) + out.shape[2:])[None]
        return imagine
    return imagine_from


def journey(street, imagine_from, seed=0, score=Score(), seconds=20.0, length=8.0, again=5):
    """Drive every scene from (0, 0) to (length, 0), planning again every `again` frames.

    The robot stands still for the first second, to watch. People always really react.
    Returns whether each scene had a collision, how long it took, and the closest anyone came.
    """
    street, rng = street.copy(), np.random.default_rng(seed)
    scenes, goal = len(street.pos), np.tile([length, 0.0], (len(street.pos), 1))
    pos, yaw, speed = np.zeros((scenes, 2)), np.zeros(scenes), np.zeros(scenes)
    people, robot, bodies, actions = [], [], [], None
    took, closest = np.full(scenes, seconds), np.full(scenes, np.inf)
    for t in range(round(seconds / DT)):
        people.append(street.pos), robot.append(pos), bodies.append(street.body())
        going = took == seconds
        gap = np.linalg.norm(street.pos - pos[:, None], axis=-1).min(1)
        closest = np.where(going, np.minimum(closest, gap), closest)
        took = np.where(going & (np.linalg.norm(goal - pos, axis=-1) < ARRIVED), t * DT, took)
        if (took < seconds).all():
            break
        if t >= HISTORY - 1:
            k = (t - HISTORY + 1) % again
            if k == 0:
                on = np.flatnonzero(took == seconds)  # no need to plan where the robot has arrived
                imagine = imagine_from(street.pick(on), np.stack(people[-HISTORY:], 1)[on],
                                       np.stack(robot[-HISTORY:], 1)[on], [b[on] for b in bodies[-HISTORY:]])
                new = plan(pos[on], yaw[on], speed[on], goal[on], imagine, rng, score,
                           None if actions is None else actions[on], rolls=(scenes, on))
                actions = np.zeros((scenes, KNOTS, 2)) if actions is None else actions.copy()
                actions[on] = new
                path, yaws, speeds = roll(pos, yaw, speed, actions)
        street.step(pos, (robot[-1] - robot[-2]) / DT if t else np.zeros_like(pos))
        if t >= HISTORY - 1:
            moving = took == seconds  # once there, it stays
            pos = np.where(moving[:, None], path[:, k], pos)
            yaw, speed = np.where(moving, yaws[:, k], yaw), np.where(moving, speeds[:, k], 0.0)
    return closest < TOUCH, took, closest
