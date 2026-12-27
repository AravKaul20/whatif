import numpy as np

from whatif.data import to_person_frame
from whatif.street import CARRY_ON, STEP_ASIDE, TOUCH, WAIT, drive, make_street, straight
from whatif.toy import DT, HISTORY, STEPS


def test_the_same_street_and_robot_give_the_same_result():
    street, path = make_street(0, 20), straight(20, 80)
    first = drive(street, path)
    assert np.array_equal(first, drive(street, path)) and street.t == 0
    assert np.array_equal(first[3], drive(street.repeat(2), np.repeat(path, 2, 0))[7])


def test_people_never_react_to_what_the_robot_has_not_done_yet():
    street, path = make_street(1, 50), straight(50, 80)
    other = path.copy()
    other[:, 40:, 1] += np.linspace(0, 3, 40)
    a, b = drive(street, path), drive(street, other)
    assert np.array_equal(a[:, :41], b[:, :41])  # position 40 was decided at frame 39
    assert not np.allclose(a[:, 41:], b[:, 41:])


def test_only_people_who_noticed_and_care_react():
    street, path = make_street(2, 300, people=1), straight(300, 80)
    moved = np.linalg.norm(drive(street, path) - drive(street, path, react=False), axis=-1).max(1)[:, 0]
    kind = street.kind[:, 0]
    assert moved[kind == CARRY_ON].max() < 1e-9
    assert np.median(moved[kind == STEP_ASIDE]) > 0.2 and np.median(moved[kind == WAIT]) > 0.2
    street.patience[:] = np.inf
    assert np.array_equal(drive(street, path), drive(street, path, react=False))


def test_people_move_like_people():
    seen = drive(make_street(3, 200), straight(200, 100))
    speed = np.linalg.norm(np.diff(seen, axis=1), axis=-1) / DT
    assert speed.max() < 2.2 and 0.7 < np.median(speed) < 1.6
    gap = np.linalg.norm(seen[:, :, :, None] - seen[:, :, None], axis=-1)[..., np.triu_indices(3, 1)[0], np.triu_indices(3, 1)[1]]
    assert (gap[:, 5:] < TOUCH * 0.6).mean() < 0.01


def test_reacting_makes_collisions_rarer_but_does_not_end_them():
    street, path = make_street(4, 400), straight(400, 100)
    hit = [(np.linalg.norm(drive(street, path, react) - path[:, :, None], axis=-1).min((1, 2)) < TOUCH).mean()
           for react in (True, False)]
    assert 0.1 < hit[0] < hit[1] - 0.1


def test_the_model_can_read_a_street():
    street, path = make_street(5, 30, people=2), straight(30, STEPS)
    root, body = [], []
    for t in range(STEPS):
        root.append(street.pos)
        body.append(street.body())
        street.step(path[:, t], np.tile([1.0, 0.0], (30, 1)))
    root, body = np.stack(root, 2).reshape(60, STEPS, 2), np.stack(body, 2).reshape(60, STEPS, 23, 3)
    batch = to_person_frame(root, body, np.repeat(path, 2, 0))
    assert np.allclose(batch.root[:, HISTORY - 1], 0, atol=1e-5) and len(batch) == 60
