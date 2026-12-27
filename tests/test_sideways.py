import numpy as np

from whatif.sideways import away_share, encounters, not_steered, robot_from_another_time, shuffle_robots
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


def test_only_the_people_asked_for_are_counted():
    root, robot, run = room(0.5)
    first = np.arange(len(root)) < 10
    share, people = away_share(root, robot, run, count=first)
    assert people == 10 and share > 0.95


def test_robot_from_another_time_is_far_off_in_time_and_drives_on_smoothly():
    track = np.arange(1000)[:, None] * np.ones(2)  # the robot's position is the frame number
    start = np.arange(0, 900, 5)
    for seed in range(50):
        robot, moved = robot_from_another_time(track, start, seed)
        assert np.array_equal(robot[:, 0, 0], moved)
        assert (np.abs(robot[:, 0, 0] - start) >= 150).all()
        assert (np.diff(robot[..., 0], axis=1) == 1).all()


def test_not_steered_uses_the_past_only_and_needs_a_known_past():
    track = np.zeros((300, 2))
    track[:, 0] = np.minimum(np.arange(300), 100) * 0.03   # drives straight on, and stops at frame 100
    track[200:, 1] = np.arange(100) * 0.03                 # drives off to the side after frame 200
    #                                     driving, stopping, parked, about to leave, leaving
    assert not_steered(track, np.array([50, 110, 150, 196, 215])).tolist() == [True, False, True, True, False]
    assert not_steered(track, np.array([5, 40])).tolist() == [False, True]
    lost = np.zeros((200, 2))
    lost[70] = np.nan
    assert not not_steered(lost, np.array([90]))[0]
