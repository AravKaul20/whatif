import numpy as np

from whatif.sideways import away_share, encounters, shuffle_robots
from whatif.toy import STEPS

TIME = np.arange(STEPS) * 0.1


def room(step, near=40, others=200):
    """People walking along +x. For the first `near`, a robot comes the other way, a little to one side.
    They then drift `step` metres away from it. Everyone else has a robot far away."""
    rng = np.random.default_rng(0)
    n = near + others
    root = np.zeros((n, STEPS, 2))
    root[..., 0], root[..., 1] = 1.2 * TIME, rng.uniform(-0.2, 0.2, (n, 1))
    robot = np.full((n, STEPS, 2), 20.0)
    side = np.where(np.arange(near) % 2 == 0, 1, -1)
    robot[:near, :, 0], robot[:near, :, 1] = 7 - 0.8 * TIME, 0.6 * side[:, None]
    late = np.clip((TIME - 0.5) / 1.0, 0, 1)
    root[..., 1] += rng.normal(0, 0.05, (n, 1)) * late
    root[:near, :, 1] -= step * side[:, None] * late
    return root, robot, np.arange(n) % 8


def test_stepping_away_is_noticed_and_stepping_closer_counts_the_other_way():
    assert away_share(*room(0.5))[0] > 0.95
    assert away_share(*room(-0.5))[0] < 0.05
    assert 0.3 < away_share(*room(0.0))[0] < 0.7


def test_only_people_with_a_robot_on_its_way_are_counted():
    assert away_share(*room(0.5, near=40))[1] == 40


def test_who_is_counted_never_depends_on_what_happens_next():
    root, robot, _ = room(0.5)
    before = encounters(root, robot)
    root[:, 5:] += 3.0
    robot[:, 5:] -= 4.0
    for a, b in zip(before, encounters(root, robot)):
        assert np.array_equal(a, b)


def test_shuffled_robots_come_from_another_recording_and_keep_driving_smoothly():
    run = np.repeat(np.arange(5), 30)
    robot = np.arange(150)[:, None, None] * np.ones((1, STEPS, 2))  # each robot path is its own row number
    for seed in range(20):
        row = shuffle_robots(robot, run, seed)[:, 0, 0].astype(int)
        assert (run[row] != run).all()
        assert (np.diff(row) == 1).mean() > 0.9  # neighbours stay neighbours
    assert np.array_equal(shuffle_robots(robot, run, 3), shuffle_robots(robot, run, 3))
