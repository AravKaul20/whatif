import sys
from pathlib import Path

import numpy as np

from whatif.crossing import HALF, SIDES, Crowd, bother, clear_start, cross, expects_reactions, make_crossing, makes_way, willing
from whatif.planner import Score, cost, keeps_walking
from whatif.street import TOUCH
from whatif.toy import DT, FUTURE


def replay(crowd, robot):
    crowd, out = crowd.copy(), []
    for t in range(robot.shape[1]):
        out.append(crowd.pos)
        crowd.step(robot[:, t], (robot[:, t] - robot[:, max(t - 1, 0)]) / DT)
    return np.stack(out, 1)


def test_people_come_from_all_four_sides_and_pass_the_middle():
    crowd = make_crossing(0, 20)
    way = np.round(crowd.vel / crowd.speed[..., None]).reshape(-1, 2)
    assert all((way == s).all(1).mean() > 0.2 for s in SIDES)
    seen = replay(crowd, np.full((20, 150, 2), 1e3))
    inside = (np.abs(seen) < HALF).all(-1).sum(-1)
    assert 8 < inside[:, 50:].mean() < 25  # a busy crossing, all the time
    assert isinstance(crowd.repeat(2), Crowd) and isinstance(crowd.pick([1, 2]), Crowd)


def test_only_keeps_the_right_people():
    crowd = make_crossing(1, 4, 10)
    few = crowd.only(np.array([[3, 1]] * 4))
    assert np.array_equal(few.pos, crowd.pos[:, [3, 1]]) and np.array_equal(few.wander, crowd.wander[:, [3, 1]])


def test_people_who_noticed_do_not_walk_into_a_robot_that_stands_still():
    crowd = make_crossing(2, 60)
    crowd.patience[:] = 0
    still = np.zeros((60, 200, 2))
    gap = np.linalg.norm(replay(crowd, still)[:, 30:], axis=-1).min((1, 2))
    blind = make_crossing(2, 60)
    blind.patience[:] = np.inf
    assert (gap < 0.3).mean() < 0.1 < 0.5 < (np.linalg.norm(replay(blind, still)[:, 30:], axis=-1).min((1, 2)) < 0.3).mean()


def test_nobody_walks_over_the_robot_before_it_can_move():
    start = np.arange(40) % 4
    crowd = make_crossing(5, 40, 100)
    robot = np.repeat((-SIDES[start] * HALF)[:, None], 20, 1)
    near = lambda c: np.linalg.norm(replay(c, robot) - robot[:, :, None], axis=-1).min((1, 2)) < TOUCH
    cleared = clear_start(crowd, start)
    assert near(crowd).mean() > 0.1 and near(cleared).mean() < 0.05
    assert (np.abs(cleared.pos) < 500).all(-1).mean() > 0.9  # almost everyone stays


def test_making_way_moves_you_away_from_where_the_robot_will_be():
    # the robot comes head-on, a little to my left (+y): I go right and slow down, and do nothing if it passes far away
    a = makes_way(np.array([[3.0, 0.3], [3.0, 2.0], [-3.0, 0.0]]), np.array([[-2.0, 0], [-2.0, 0], [-1.0, 0]]))
    assert a[0, 1] < -0.5 and np.allclose(a[1], 0) and np.allclose(a[2], 0)


def test_watching_tells_who_makes_way():
    robot = np.stack([4 - 1.0 * np.arange(25) * DT, np.full(25, 0.2)], -1)[None]
    people = np.zeros((1, 25, 2, 2))
    for i, w in enumerate((0.0, 1.0)):
        p, v = np.zeros(2), np.array([1.0, 0])
        for t in range(25):
            people[0, t, i] = p
            u = (robot[0, t] - robot[0, t - 1]) / DT if t else np.array([-1.0, 0])
            v = v + w * makes_way(robot[0, t] - p, u - v) * DT
            p = p + v * DT
    w = willing(people, robot)[0]
    assert w[0] < 0.3 and w[1] > 0.7
    assert np.allclose(willing(people[:, :2], robot[:, :2]), 0.5)  # nothing seen yet


def test_imagined_people_only_react_to_what_the_robot_has_done():
    rng = np.random.default_rng(0)
    people = np.cumsum(rng.normal(0.1, 0.02, (3, 10, 5, 2)), 1)
    robot = np.cumsum(np.full((3, 10, 2), 0.1), 1) + 1
    paths = robot[:, -1][:, None, None] + np.cumsum(np.full((3, 4, FUTURE, 2), -0.1), 2)
    imagine = expects_reactions()(None, people, robot)  # it never gets to see the simulator
    late = paths.copy()
    late[:, :, 15:] += 1.0
    a, b = imagine(paths), imagine(late)
    assert a.shape == (3, 3, 4, FUTURE, 5, 2)
    assert np.allclose(a[:, :, :, :15], b[:, :, :, :15]) and not np.allclose(a[:, :, :, 15:], b[:, :, :, 15:])


def test_the_robot_gets_across_an_empty_crossing_and_bothers_nobody():
    crowd = make_crossing(3, 4, 5)
    crowd.pos += 1e3
    crowd.goal += 1e3
    trip = cross(crowd, keeps_walking, np.array([0, 1, 2, 3]), np.array([2, 2, 1, 0]), tries=24, rounds=2)
    assert not trip["hit"].any() and (trip["took"] < 14).all()
    assert np.allclose(trip["robot"][0, 0], [-HALF, 0]) and np.linalg.norm(trip["robot"][0, -1] - [HALF, 0]) < 0.7
    assert np.linalg.norm(np.diff(trip["robot"], axis=1), axis=-1).max() < 0.13
    assert np.allclose(bother(crowd, trip), 0)


def test_a_trip_can_be_repeated_exactly():
    crowd = make_crossing(4, 3, 30)
    a, b = (cross(crowd, expects_reactions(), 0, 1, seed=1, tries=16, rounds=1, seconds=6) for _ in range(2))
    assert np.array_equal(a["robot"], b["robot"]) and np.array_equal(a["people"], b["people"])
    assert (a["hit"] == (a["closest"] < TOUCH)).all() and (bother(crowd, a) >= 0).all()


def test_pushing_people_costs_the_robot():
    paths = np.zeros((1, 2, FUTURE, 2))
    alone = np.full((1, 1, 2, FUTURE, 3, 2), 5.0)
    people = alone.copy()
    people[0, 0, 1, 10:, 0, 1] += 0.5  # with the second path, one of the three ends up half a metre off
    price = lambda push: cost(paths, people, np.array([[9.0, 0]]), Score(push=push), alone)[0]
    assert np.allclose(price(0.0)[0], price(0.0)[1]) and np.allclose(price(2.0) - price(0.0), [0, 1.0])


def test_the_grading_follows_the_rule():
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    from grade_crossing import compare, passes
    base = {"hit": [1] * 20 + [0] * 80, "took": [10.0, 11.0] * 50, "pushed": [1.0] * 100}
    good = {**base, "hit": [0] * 100}
    slow = {**good, "took": [10.5, 11.5] * 50}
    assert passes(compare(good, base)) and not passes(compare(slow, base)) and not passes(compare(base, base))
