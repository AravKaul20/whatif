import numpy as np

from whatif.course import NOW, balanced_share, plant, turns
from whatif.toy import STEPS

TIME = np.arange(STEPS) * 0.1


def room(near=80, others=200):
    """People walk along +x. For the first `near` a robot comes the other way, on their left or
    right, and turns to their left or right after frame 4. Everyone else has a robot far away."""
    rng = np.random.default_rng(0)
    n = near + others
    root = np.zeros((n, STEPS, 2))
    root[..., 0], root[..., 1] = 1.2 * TIME, rng.uniform(-0.2, 0.2, (n, 1))
    k = np.arange(near)
    side, turn = np.where(k % 2 == 0, 1, -1), np.where(k % 4 < 2, 1, -1)
    robot = np.full((n, STEPS, 2), 30.0)
    robot[:near, :, 0] = 8 - 0.8 * TIME
    robot[:near, :, 1] = 0.7 * side[:, None] + 0.3 * turn[:, None] * np.maximum(TIME - 0.4, 0)
    late = np.clip((TIME - 1.4) / 0.5, 0, 1)
    root[..., 1] += rng.normal(0, 0.05, (n, 1)) * late
    return root, robot, np.arange(n) % 8, side, turn


def test_it_finds_who_and_which_way():
    root, robot, _, side, turn = room()
    who, compare, turned, was = turns(root, robot)
    assert who[:80].all() and not who[80:].any() and compare[80:].all()
    assert np.array_equal(turned[:80], turn) and np.array_equal(was[:80], side)


def test_stepping_away_from_the_turn_is_found_but_avoiding_the_old_place_cancels_out():
    root, robot, run, _, _ = room()
    assert balanced_share(plant(root, robot, 0.5), robot, run)[0] > 0.95
    assert balanced_share(plant(root, robot, -0.5), robot, run)[0] < 0.05
    total, out, n_out, across, n_across = balanced_share(plant(root, robot, 0.5, "place"), robot, run)
    assert out > 0.95 and across < 0.05 and abs(total - 0.5) < 0.05
    assert n_out == n_across == 40


def test_who_counts_never_depends_on_what_happens_next():
    root, robot, _, _, _ = room()
    before = turns(root, robot)
    root[:, NOW + 1:] += 3.0
    robot[:, NOW + 1:] -= 4.0
    for a, b in zip(before, turns(root, robot)):
        assert np.array_equal(a, b)


def test_a_planted_step_starts_only_after_the_turn():
    root, robot, _, _, _ = room()
    moved = plant(root, robot, 0.5) - root
    assert (moved[:, :NOW + 1] == 0).all() and (moved[80:] == 0).all()
    assert 0.4 < np.abs(moved[:80, -1, 1]).min()


def test_a_later_turn_replaces_only_the_turn():
    root, robot, _, side, turn = room()
    who, _, turned, was = turns(root, robot, later=robot[:, :NOW + 1] * [1, -1])
    assert who[:80].all()
    assert np.array_equal(turned[:80], -turn) and np.array_equal(was[:80], side)
