"""A busy crossing: people walk in from all four sides, and the robot goes from any side to any other.

The crowd follows street.py's rules, plus one: people who noticed the robot do not walk into it. The robot
does not know those rules. It either assumes that everyone keeps walking, or uses a simpler rule of its own
(`expects_reactions`) and watches each person to see how much they really make way.

WARNING: these people are made up. A robot that does well here is not shown to be safe around real people.
"""
from dataclasses import fields

import numpy as np

from .planner import ARRIVED, KNOTS, Score, keeps_walking, plan, roll
from .street import MIX, TOUCH, Street
from .toy import DT, FUTURE, HISTORY

SIDES = np.array([[1.0, 0], [0, 1], [-1, 0], [0, -1]])  # the way you walk when you come in from side 0, 1, 2, 3
HALF = 6.0          # metres from the middle to where the robot starts and stops
LANE = 2.5          # people walk up to this far from the middle line
NEAREST = 12        # the robot thinks about this many people
CALM = 0.6          # seconds people take to get back to their own speed, in the robot's rule


class Crowd(Street):
    def step(self, robot, robot_vel, react=True):
        super().step(robot, robot_vel, react)
        gap = self.pos - robot[:, None]
        apart = np.maximum(np.linalg.norm(gap, axis=-1), 1e-6)
        shove = 2.0 * np.exp((TOUCH - apart) / 0.35) * (self.noticed & react)  # as strong as between two people
        push = (shove / apart)[..., None] * gap * DT
        self.vel, self.pos = self.vel + push, self.pos + push * DT

    def only(self, who):
        """Just these people of every scene. who: (S, M)."""
        rows = np.arange(len(who))[:, None]
        return Crowd(**{f.name: getattr(self, f.name)[rows, who] if f.name != "t" else self.t for f in fields(self)})


def make_crossing(seed, scenes, people=48, seconds=30.0):
    """people: how many pass the middle of the crossing during `seconds`, evenly spread over time and sides."""
    rng = np.random.default_rng(seed)
    shape, steps = (scenes, people), round(seconds / DT) + FUTURE + 1
    along = SIDES[rng.integers(4, size=shape)]
    left = np.stack([-along[..., 1], along[..., 0]], -1)
    speed = rng.uniform(0.8, 1.5, shape)
    middle = left * rng.uniform(-LANE, LANE, shape)[..., None]
    pos = middle - along * (speed * rng.uniform(-4.0, seconds, shape))[..., None]
    heading = np.arctan2(along[..., 1], along[..., 0])
    wander = np.zeros(shape + (steps,))
    for t in range(1, steps):
        wander[..., t] = 0.95 * wander[..., t - 1] + rng.normal(0, 0.03, shape)
    held = lambda x: np.repeat(x, 8, -1)[..., :steps]
    blocks = shape + (steps // 8 + 1,)
    return Crowd(pos=pos, vel=along * speed[..., None], goal=middle + along * 60.0, speed=speed,
                 kind=rng.choice(3, shape, p=MIX), patience=rng.exponential(0.6, shape), shown=np.zeros(shape),
                 push=rng.uniform(1.5, 4.0, shape), phase=rng.uniform(0, 2 * np.pi, shape), body_yaw=heading,
                 head_yaw=heading.copy(), wander=wander, glance=held(rng.normal(0, 0.35, blocks)),
                 looks=held(rng.random(blocks) < 0.6))


def clear_start(crowd, start, seconds=2.5, room=1.0):
    """Take away the people who would walk over the robot's starting place before it can move.

    The robot stands still for a second to watch. Without this, most bumps happen there, whatever the robot plans.
    """
    crowd = crowd.copy()
    place = -SIDES[np.broadcast_to(start, len(crowd.pos))][:, None] * HALF
    times = np.arange(0, seconds, DT)[:, None, None, None]
    closest = np.linalg.norm(crowd.pos + crowd.vel * times - place, axis=-1).min(0)
    crowd.pos = crowd.pos + 1e3 * (closest < room)[..., None]
    crowd.goal = crowd.goal + 1e3 * (closest < room)[..., None]
    return crowd


def makes_way(gap, closing):
    """The robot's own guess at how someone who makes way speeds up, slows down or turns. Shapes (..., 2), m/s^2.

    gap: from the person to the robot. closing: how fast the gap changes. They look ahead to the closest moment
    and move away from where the robot will then be. Not how the crowd works: it only feels where the robot is now.
    """
    when = np.clip(-(gap * closing).sum(-1) / ((closing ** 2).sum(-1) + 1e-6), 0, 3)
    miss = gap + closing * when[..., None]
    far = np.maximum(np.linalg.norm(miss, axis=-1), 0.05)
    urgent = np.clip(1 - far / 1.2, 0, 1) * (1 - when / 3) * (np.linalg.norm(gap, axis=-1) < 5)
    return -miss * (3.0 * urgent / far)[..., None]


def willing(people, robot, first_guess=0.5, faith=0.2):
    """How much each person has made way so far: 0 not at all, 1 as `makes_way` says. Shape (S, K).

    The best fit of what they did to what the rule says, pulled towards a first guess until there is evidence:
        w = (sum of said * did + faith * first_guess) / (sum of said^2 + faith)
    """
    v, u = np.diff(people, axis=1) / DT, np.diff(robot, axis=1)[:, :, None] / DT
    if v.shape[1] < 2:
        return np.full((people.shape[0], people.shape[2]), first_guess)
    did = np.diff(v, axis=1) / DT
    said = makes_way(robot[:, 1:-1, None] - people[:, 1:-1], u[:, :-1] - v[:, :-1])
    return np.clip(((said * did).sum((1, 3)) * DT + faith * first_guess) / ((said ** 2).sum((1, 3)) * DT + faith), 0, 1)


def expects_reactions(watch=True, unsure=0.3):
    """Imagine people who make way, each as much as they have so far. Three futures: a bit less, that much, a bit more."""
    def imagine_from(street, people, robot, bodies=None):
        now, v0 = people[:, -1], (people[:, -1] - people[:, -4]) / (3 * DT)
        w = willing(people, robot) if watch else np.full(now.shape[:2], 0.5)
        w = np.clip(np.stack([w - unsure, w, w + unsure]), 0, 1)[:, :, None, :, None]

        def imagine(paths):
            s, n, frames = paths.shape[:3]
            pos = np.broadcast_to(now[None, :, None], (3, s, n) + now.shape[1:]).copy()
            own = v0[None, :, None]
            v, before, out = np.broadcast_to(own, pos.shape).copy(), robot[:, None, -1].repeat(n, 1), []
            for t in range(frames):
                here = paths[:, :, t]
                a = makes_way(here[None, :, :, None] - pos, ((here - before) / DT)[None, :, :, None] - v)
                v = v + ((own - v) / CALM + w * a) * DT
                pos, before = pos + v * DT, here
                out.append(pos)
            return np.stack(out, 3)
        return imagine
    return imagine_from


def cross(crowd, imagine_from, start=0, goal=2, seed=0, score=Score(), seconds=25.0, again=3, tries=64, rounds=4, peek=False):
    """Drive the robot across. start, goal: sides (a number, or one per scene), as the side you come from.

    peek: hand the imaginer the simulator itself. Only for planners that are meant to cheat.
    Returns a dict: hit, took, closest, and robot (S, T, 2) and people (S, T, K, 2) for the whole trip.
    """
    crowd, rng, scenes = crowd.copy(), np.random.default_rng(seed), len(crowd.pos)
    start, goal = (np.broadcast_to(x, scenes) for x in (start, goal))
    pos, goal = -SIDES[start] * HALF, -SIDES[goal] * HALF
    to = goal - pos
    yaw, speed = np.arctan2(to[:, 1], to[:, 0]), np.zeros(scenes)
    people, robot, actions, took = [], [], None, np.full(scenes, seconds)
    for t in range(round(seconds / DT)):
        people.append(crowd.pos), robot.append(pos)
        took = np.where((took == seconds) & (np.linalg.norm(goal - pos, axis=-1) < ARRIVED), t * DT, took)
        on = np.flatnonzero(took == seconds)
        if len(on) and t >= HISTORY - 1:
            k = (t - HISTORY + 1) % again
            if k == 0:
                near = np.argsort(np.linalg.norm(crowd.pos[on] - pos[on, None], axis=-1), 1)[:, :NEAREST]
                seen = np.stack(people[-3 * HISTORY:], 1)[on][np.arange(len(on))[:, None, None], np.arange(min(len(people), 3 * HISTORY))[:, None], near[:, None]]
                imagine = imagine_from(crowd.pick(on).only(near) if peek else None, seen, np.stack(robot[-3 * HISTORY:], 1)[on], None)
                alone = keeps_walking(None, seen, None, None) if score.push else None
                new = plan(pos[on], yaw[on], speed[on], goal[on], imagine, rng, score, None if actions is None else actions[on],
                           tries=tries, rounds=rounds, rolls=(scenes, on), alone=alone)
                actions = np.zeros((scenes, KNOTS, 2)) if actions is None else actions.copy()
                actions[on] = new
                path, yaws, speeds = roll(pos, yaw, speed, actions)
        crowd.step(pos, (robot[-1] - robot[-2]) / DT if t else np.zeros_like(pos))
        if len(on) and t >= HISTORY - 1:
            go = took == seconds
            pos = np.where(go[:, None], path[:, k], pos)
            yaw, speed = np.where(go, yaws[:, k], yaw), np.where(go, speeds[:, k], 0.0)
        elif not len(on):
            break
    people, robot = np.stack(people, 1), np.stack(robot, 1)
    gap = np.linalg.norm(people - robot[:, :, None], axis=-1).min(-1)
    gap = np.where(np.arange(gap.shape[1]) * DT <= took[:, None], gap, np.inf)
    return {"hit": gap.min(1) < TOUCH, "took": took, "closest": gap.min(1), "robot": robot, "people": people}


def bother(crowd, trip):
    """How far the robot pushed people off the way they would have gone without it: metres, summed over people. (S,)

    The same crowd is replayed as if the robot were not there. Counted up to the robot's arrival.
    """
    alone, total = crowd.copy(), 0
    far = np.full((len(crowd.pos), 2), 1e3)
    for t in range(trip["people"].shape[1]):
        there = (t * DT <= trip["took"])[:, None]
        total = np.maximum(total, np.linalg.norm(trip["people"][:, t] - alone.pos, axis=-1) * there)
        alone.step(far, 0 * far, react=False)
    return total.sum(1)
