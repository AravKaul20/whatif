import numpy as np

from whatif.planner import KNOTS, TOP_SPEED, journey, keeps_walking, knows_everything, plan, roll
from whatif.street import TOUCH, make_street
from whatif.toy import DT, FUTURE


def watch(street, frames=10):
    """Stand still at (0, 0) and look."""
    people, robot = [], np.zeros((len(street.pos), frames, 2))
    for t in range(frames):
        people.append(street.pos)
        if t < frames - 1:
            street.step(robot[:, 0], robot[:, 0] * 0)
    return np.stack(people, 1), robot


def test_the_robot_cannot_jump_or_go_too_fast():
    wild = np.random.default_rng(0).normal(0, 5, (50, KNOTS, 2)).clip([0, -1.5], [TOP_SPEED, 1.5])
    path, _, speed = roll(np.zeros((50, 2)), np.zeros(50), np.zeros(50), wild)
    assert path.shape == (50, FUTURE, 2) and speed.max() <= TOP_SPEED
    assert np.linalg.norm(np.diff(path, axis=1), axis=-1).max() <= TOP_SPEED * DT + 1e-9
    assert np.linalg.norm(path[:, 0], axis=-1).max() <= 0.2 * DT + 1e-9  # it starts from standing still


def test_the_one_who_knows_everything_is_right_frame_by_frame():
    street = make_street(0, 6)
    people, robot = watch(street)
    paths = np.cumsum(np.random.default_rng(0).uniform(-0.02, 0.1, (6, 4, FUTURE, 2)), 2)
    imagined = knows_everything()(street, people, robot, None)(paths)[0]
    for k in range(4):
        real, now, before = street.copy(), robot[:, -1], robot[:, -2]
        for t in range(FUTURE):
            real.step(now, (now - before) / DT)
            assert np.allclose(real.pos, imagined[:, k, t])
            before, now = now, paths[:, k, t]


def test_keeping_walking_starts_one_step_from_now():
    street = make_street(1, 5)
    people, robot = watch(street)
    people = people[:, :1] + np.arange(10)[None, :, None, None] * [0.1, 0.0]
    future = keeps_walking(street, people, robot, None)(np.zeros((5, 3, FUTURE, 2)))[0]
    assert np.allclose(future[:, :, 0], people[:, None, -1] + [0.1, 0])
    assert np.allclose(future[:, :, -1], people[:, None, -1] + [3.0, 0])


def test_on_an_empty_street_it_drives_straight_there():
    street = make_street(2, 10)
    street.pos += 1000
    street.goal += 1000
    hit, took, _ = journey(street, keeps_walking)
    assert not hit.any() and took.max() < 0.9 + 7.5 / TOP_SPEED + 0.5


def test_planning_beats_driving_blind():
    street = make_street(3, 60)
    blind = lambda *_: lambda paths: np.full((1,) + paths.shape[:3] + (3, 2), 1000.0)
    assert journey(street, keeps_walking)[0].mean() < journey(street, blind)[0].mean() - 0.1
