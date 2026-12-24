import numpy as np

from whatif.planted import step_aside
from whatif.toy import HISTORY, STEPS

TIME = np.arange(STEPS) * 0.1


def straight(start, velocity):
    return (np.asarray(start) + TIME[:, None] * np.asarray(velocity))[None]


def test_people_step_the_full_distance_away_from_the_side_the_robot_passes_on():
    person = straight([0, 0], [1.2, 0])
    for side in (+1, -1):  # the robot comes towards them, 0.5 m to their left or right
        moved = step_aside(person, straight([5.5, 0.5 * side], [-0.3, 0]), 0.6)[0]
        assert np.allclose(moved[:, 0], 0)  # only sideways
        assert np.isclose(moved[:, 1].min() if side > 0 else moved[:, 1].max(), -0.6 * side, atol=0.03)


def test_nobody_moves_for_a_robot_that_stays_away():
    person = straight([0, 0], [1.2, 0])
    assert (step_aside(person, straight([5, 4], [-1.0, 0]), 0.6) == 0).all()


def test_twice_the_distance_moves_people_twice_as_far():
    scene = straight([0, 0], [1.2, 0]), straight([4, -0.5], [-0.8, 0])
    assert np.allclose(step_aside(*scene, 0.6), 2 * step_aside(*scene, 0.3))


def test_someone_standing_backs_away_and_drifts_back_afterwards():
    moved = step_aside(straight([0, 0], [0, 0]), straight([3, 0.8], [-1.5, 0]), 0.6)[0]
    distance = np.linalg.norm(moved, axis=-1)
    assert distance.max() > 0.55 and moved[:, 1].max() <= 0  # away from the robot, which is on their left
    assert distance[-1] < 0.2


def test_the_reaction_never_uses_the_future():
    person, robot = straight([0, 0], [1.2, 0]), straight([5, 0.5], [-0.8, 0])
    later = 25
    other_person, other_robot = person.copy(), robot.copy()
    other_person[:, later:] += 3.0
    other_robot[:, later:] += 5.0
    a, b = step_aside(person, robot, 0.6), step_aside(other_person, other_robot, 0.6)
    assert np.array_equal(a[:, :later], b[:, :later]) and not np.array_equal(a[:, later:], b[:, later:])
    assert later > HISTORY
