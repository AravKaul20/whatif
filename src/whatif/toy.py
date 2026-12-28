"""A toy world: one person, one robot, and a rewind button.

The rewind button is the point. In a recording you see one future. Here you can
replay the same person from the same moment with a different robot plan, so the
true reaction is known exactly.

WARNING: the clue the body gives away is planted by this file. Attentive people
look at the robot, and only attentive people react. A model that finds the clue
proves that the pipeline works. It says nothing about real people.
"""
from dataclasses import dataclass, replace

import numpy as np

from .skeleton import walking_body

DT = 0.1        # seconds per frame
HISTORY = 10    # frames the model sees (1 second)
FUTURE = 30     # frames it predicts (3 seconds)
STEPS = HISTORY + FUTURE
COMFORT = 1.5   # metres of space an attentive person tries to keep
LOOK_AHEAD = 2.0  # seconds before a near miss that they start to move

# Chapter 2: other things people could do about a robot. "turner" is the only kind in chapter 1.
#                 turn (degrees, + is away)   which way         change of speed
KINDS = {"turner": (75, "away from the robot", -0.6),
         "slower": (0, None, -0.85),
         "hurrier": (0, None, 0.7),
         "same-sider": (75, "always their own side", 0.0),
         "curious": (-35, "away from the robot", -0.4)}


@dataclass
class People:
    """Everything about N people that stays fixed when a scene is replayed."""
    speed: np.ndarray       # preferred walking speed, m/s
    attentive: np.ndarray   # has this person noticed the robot?
    side: np.ndarray        # +1 or -1: which way they dodge when it is a tie
    phase: np.ndarray       # where in the walking cycle they start
    wander: np.ndarray      # (N, STEPS) natural wobble in heading
    glance: np.ndarray      # (N, STEPS) is an attentive person looking right now?
    head_noise: np.ndarray  # (N, STEPS)
    kind: np.ndarray        # which of KINDS, by number
    comfort: np.ndarray     # metres of space they want
    look_ahead: np.ndarray  # seconds
    strength: np.ndarray    # how strongly they react. 1 in chapter 1

    @property
    def n(self):
        return len(self.speed)


def sample_people(rng, n, kinds=None) -> People:
    """kinds: names from KINDS, equally common, with settings that differ from person to person.
    None gives the people of chapter 1, who all follow one rule with one setting."""
    wander = np.zeros((n, STEPS))
    for t in range(1, STEPS):
        wander[:, t] = 0.95 * wander[:, t - 1] + rng.normal(0, 0.015, n)
    blocks = rng.random((n, STEPS // 5 + 1)) < 0.7
    people = People(
        speed=rng.uniform(0.9, 1.5, n),
        attentive=rng.random(n) < 0.5,
        side=rng.choice([-1.0, 1.0], n),
        phase=rng.uniform(0, 2 * np.pi, n),
        wander=wander,
        glance=np.repeat(blocks, 5, axis=1)[:, :STEPS],
        head_noise=rng.normal(0, 0.2, (n, STEPS)),
        kind=np.zeros(n, int), comfort=np.full(n, COMFORT), look_ahead=np.full(n, LOOK_AHEAD), strength=np.ones(n),
    )
    if kinds is not None:
        names = list(KINDS)
        people.kind = rng.choice([names.index(k) for k in kinds], n)
        people.comfort = rng.uniform(0.8, 2.5, n)
        people.look_ahead = rng.uniform(1.0, 3.5, n)
        people.strength = rng.uniform(0.6, 1.3, n)
    return people


def robot_approach(rng, people):
    """Robot path during the history: a straight line that leads to an encounter."""
    n = people.n
    heading = rng.uniform(np.deg2rad(100), np.deg2rad(260), n)  # crossing to head-on
    speed = rng.uniform(0.6, 1.4, n)
    # Seconds until they would meet. Always more than LOOK_AHEAD, so when the
    # prediction starts, people may have looked at the robot but nobody has moved
    # aside yet. At that moment the head can tell you something the path cannot.
    meet = rng.uniform(2.1, 2.9, n)
    now_x = people.speed * (HISTORY - 1) * DT
    meet_point = np.stack([now_x + people.speed * meet, rng.uniform(-0.6, 0.6, n)], -1)
    velocity = speed[:, None] * np.stack([np.cos(heading), np.sin(heading)], -1)
    times = (np.arange(HISTORY) - (HISTORY - 1)) * DT
    now = meet_point - velocity * meet[:, None]
    path = now[:, None] + velocity[:, None] * times[None, :, None]
    return path, heading, speed


def robot_plan(rng, people, start, heading, speed, policy="random"):
    """Robot path for the future: hold a turn for 1.5 s while changing speed.

    policy="random": the plan has nothing to do with the person.
    policy="polite": the robot makes way for people who have not noticed it.
        This is how a careful human operator drives, and it ties the plan to
        something hidden about the person. See docs/CONCEPTS.md, section 5.
    """
    n = people.n
    turn = np.deg2rad(rng.uniform(-60, 60, n))
    factor = rng.uniform(0.0, 1.4, n)
    if policy == "polite":
        gives_way = np.where(people.attentive, rng.random(n) < 0.1, rng.random(n) < 0.9)
        turn = np.where(gives_way, np.sign(turn) * np.deg2rad(rng.uniform(35, 60, n)),
                        np.deg2rad(rng.uniform(-8, 8, n)))
        factor = np.where(gives_way, rng.uniform(0.0, 0.6, n), rng.uniform(0.9, 1.2, n))
    elif policy != "random":
        raise ValueError(f"unknown policy: {policy}")

    path, pos, yaw, v = np.zeros((n, FUTURE, 2)), start.copy(), heading.copy(), speed.copy()
    for t in range(FUTURE):
        yaw = yaw + (turn * DT if t * DT < 1.5 else 0.0)
        v = v + (factor * speed - v) * DT / 0.4
        pos = pos + v[:, None] * np.stack([np.cos(yaw), np.sin(yaw)], -1) * DT
        path[:, t] = pos
    return path


def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def simulate(people: People, robot: np.ndarray):
    """Walk everyone forward. Same people + same robot path = same result.

    The person at frame t only uses the robot's motion up to frame t. They react
    to what the robot does, never to a plan they could not know about.
    """
    n = people.n
    pos, vel = np.zeros((n, 2)), np.stack([people.speed, np.zeros(n)], -1)
    body_yaw, head_yaw, phase = np.zeros(n), np.zeros(n), people.phase.copy()
    root = np.zeros((n, STEPS, 2))
    body = np.zeros((n, STEPS, 23, 3), dtype=np.float32)
    turn = np.deg2rad([k[0] for k in KINDS.values()])[people.kind]
    own_side = np.array([k[1] == "always their own side" for k in KINDS.values()])[people.kind]
    pace = np.array([k[2] for k in KINDS.values()])[people.kind]

    for t in range(STEPS):
        robot_vel = (robot[:, t] - robot[:, t - 1]) / DT if t else (robot[:, 1] - robot[:, 0]) / DT
        gap, closing = robot[:, t] - pos, robot_vel - vel
        when = np.clip(-(gap * closing).sum(-1) / ((closing ** 2).sum(-1) + 1e-6), 0, None)
        miss = gap + closing * when[:, None]  # where the robot will be at its closest
        bearing = _wrap(np.arctan2(gap[:, 1], gap[:, 0]) - body_yaw)
        in_view = np.abs(bearing) < np.deg2rad(100)

        urgency = (np.clip(1 - np.linalg.norm(miss, axis=-1) / people.comfort, 0, 1)
                   * np.clip(1 - when / people.look_ahead, 0, 1) ** 0.5)
        urgency = urgency * people.attentive * in_view * people.strength
        lateral = miss[:, 1]  # everyone walks along +x, so +y is their left
        dodge = np.where(own_side | (np.abs(lateral) < 0.15), people.side, -np.sign(lateral))

        want_yaw = people.wander[:, t] + dodge * urgency * turn
        want_speed = people.speed * np.clip(1 + pace * urgency, 0.15, 1.6)
        want_vel = want_speed[:, None] * np.stack([np.cos(want_yaw), np.sin(want_yaw)], -1)

        # The body turns quickly, the path follows more slowly.
        body_yaw = body_yaw + _wrap(want_yaw - body_yaw) * DT / 0.15
        vel = vel + (want_vel - vel) * DT / 0.5
        looking = people.attentive & people.glance[:, t] & in_view
        want_head = np.where(looking, body_yaw + bearing, body_yaw) + people.head_noise[:, t]
        head_yaw = head_yaw + _wrap(want_head - head_yaw) * DT / 0.15

        if t:
            pos = pos + vel * DT
        walk = np.linalg.norm(vel, axis=-1)
        phase = phase + 2 * np.pi * 0.85 * walk * DT
        root[:, t] = pos
        body[:, t] = walking_body(body_yaw, head_yaw, phase, walk)
    return root, body


def another_day(rng, people: People) -> People:
    """The same people at another time: same speed, kind, settings and whether they notice robots, but a new
    wobble, new glances and a new place in the walking cycle."""
    new = sample_people(rng, people.n)
    return replace(people, wander=new.wander, glance=new.glance, head_noise=new.head_noise, phase=new.phase)


def make_scenes(seed, n, policy="random", plans=1, kinds=None):
    """N scenes, each replayed with `plans` different robot plans.

    Returns a dict of arrays. Leading axes are (plans, N).
    """
    rng = np.random.default_rng(seed)
    people = sample_people(rng, n, kinds)
    approach, heading, speed = robot_approach(rng, people)
    out = {"root": [], "body": [], "robot": []}
    for _ in range(plans):
        plan = robot_plan(rng, people, approach[:, -1], heading, speed, policy)
        robot = np.concatenate([approach, plan], axis=1)
        root, body = simulate(people, robot)
        out["root"].append(root)
        out["body"].append(body)
        out["robot"].append(robot)
    out = {k: np.stack(v) for k, v in out.items()}
    out["attentive"] = people.attentive
    out["kind"] = people.kind
    return out


def make_days(seed, n, days=4, plans=1, kinds=None):
    """N people who each meet the robot on several days. Everyone's last day is replayed with `plans` robot plans.

    Returns a list of (root, body, robot): one for each earlier day, then one for each plan of the last day.
    """
    rng = np.random.default_rng(seed)
    people, out = sample_people(rng, n, kinds), []
    for day in range(days):
        today = another_day(rng, people)
        approach, heading, speed = robot_approach(rng, today)
        for _ in range(plans if day == days - 1 else 1):
            plan = robot_plan(rng, today, approach[:, -1], heading, speed)
            robot = np.concatenate([approach, plan], axis=1)
            out.append((*simulate(today, robot), robot))
    return out
