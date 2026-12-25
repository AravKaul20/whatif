import numpy as np
import torch

from whatif.data import Batch, to_person_frame
from whatif.planted import step_aside, vary_plans, walk_straight
from whatif.toy import HISTORY, STEPS
from whatif.training import pick_scenes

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


def test_varied_plans_share_the_past_and_go_on_stop_or_turn():
    robot = np.repeat(straight([5, 0.5], [-0.8, 0]), 4000, axis=0)
    varied = vary_plans(robot, seed=0)
    assert np.array_equal(varied[:, :HISTORY], robot[:, :HISTORY])

    as_recorded = (varied == robot).all((1, 2))
    stopped = (varied[:, HISTORY:] == robot[:, HISTORY - 1:HISTORY]).all((1, 2))
    turned = ~as_recorded & ~stopped
    assert abs(as_recorded.mean() - 0.25) < 0.03 and abs(stopped.mean() - 0.25) < 0.03

    # A turning robot keeps its speed, and turns 30 to 90 degrees to either side.
    steps = np.diff(varied[turned][:, HISTORY - 1:], axis=1)
    assert np.allclose(np.linalg.norm(steps, axis=-1), 0.08)
    angle = np.degrees(np.arctan2(-steps[:, 0, 1], -steps[:, 0, 0]))
    assert abs(angle).min() >= 30 and abs(angle).max() <= 90
    assert abs((angle > 0).mean() - 0.5) < 0.05


def test_varied_plans_depend_only_on_the_seed():
    robot = np.repeat(straight([5, 0.5], [-0.8, 0]), 50, axis=0)
    assert np.array_equal(vary_plans(robot, seed=1), vary_plans(robot, seed=1))
    assert not np.array_equal(vary_plans(robot, seed=1), vary_plans(robot, seed=2))


def test_a_new_plan_leaves_the_history_and_the_body_as_they_were():
    # The training script relies on this: it keeps one copy of the body for all the plans it draws.
    rng = np.random.default_rng(0)
    root = np.repeat(straight([0, 0], [1.2, 0]), 200, axis=0)
    robot = np.repeat(straight([3, 0.5], [-0.8, 0]), 200, axis=0)
    body = rng.normal(size=(200, STEPS, 23, 3))
    scenes = []
    for plan in (robot, vary_plans(robot, seed=3)):
        scenes.append(to_person_frame(root + step_aside(root, plan, 0.6), body, plan))
    a, b = scenes
    assert torch.equal(a.body, b.body) and torch.equal(a.root[:, :HISTORY], b.root[:, :HISTORY])
    assert not torch.equal(a.root, b.root)


def test_close_encounters_can_be_drawn_more_often():
    root = np.repeat(straight([0, 0], [1.2, 0]), 1000, axis=0)
    robot = np.repeat(straight([4, 5], [0, 0]), 1000, axis=0)
    robot[:50] = straight([4, 0.5], [-0.8, 0])  # only 50 of 1,000 robots come close
    data = Batch(*(torch.as_tensor(x, dtype=torch.float32) for x in (root, np.zeros((1000, STEPS, 23, 3)), robot)))
    torch.manual_seed(0)
    usual = torch.cat([pick_scenes(data, 128) for _ in range(50)])
    often = torch.cat([pick_scenes(data, 128, torch.arange(50), 0.75) for _ in range(50)])
    assert abs((usual < 50).float().mean() - 0.05) < 0.02
    assert abs((often < 50).float().mean() - (0.75 + 0.25 * 0.05)) < 0.02
    assert often.max() > 900  # the other scenes still turn up


def test_the_usual_training_draws_the_same_scenes_as_before():
    # Otherwise the earlier results could no longer be repeated.
    torch.manual_seed(7)
    before = torch.randint(0, 1000, (128,))
    torch.manual_seed(7)
    assert torch.equal(pick_scenes(range(1000), 128), before)


def test_straightened_people_keep_their_place_and_average_speed():
    rng = np.random.default_rng(0)
    root = np.repeat(straight([1, 2], [1.2, 0.3]), 20, axis=0) + rng.normal(0, 0.05, (20, STEPS, 2))
    line = walk_straight(root)
    now = HISTORY - 1
    assert np.allclose(line[:, now], root[:, now])
    steps = np.diff(line, axis=1)
    assert np.allclose(steps, steps[:, :1])  # the same step every frame
    assert np.allclose(steps[:, 0] * now, root[:, now] - root[:, 0])


def test_straightening_never_uses_the_future():
    root = straight([0, 0], [1.2, 0])
    other = root.copy()
    other[:, HISTORY:] += 3.0
    assert np.array_equal(walk_straight(root), walk_straight(other))
