import numpy as np
import pytest

from whatif.skeleton import INDEX, visible_mask, walking_body
from whatif.toy import HISTORY, make_scenes


def test_rewind_gives_the_same_past_and_a_different_future():
    s = make_scenes(0, 200, plans=2)
    assert np.array_equal(s["root"][0][:, :HISTORY], s["root"][1][:, :HISTORY])
    assert np.array_equal(s["body"][0][:, :HISTORY], s["body"][1][:, :HISTORY])
    assert not np.allclose(s["root"][0][:, -1], s["root"][1][:, -1])


def test_people_who_have_not_noticed_the_robot_never_react():
    s = make_scenes(1, 200, plans=2)
    change = np.abs(s["root"][0] - s["root"][1]).max((1, 2))
    assert change[~s["attentive"]].max() == 0
    assert np.median(change[s["attentive"]]) > 0.1


def test_same_seed_same_world():
    a, b = make_scenes(3, 20), make_scenes(3, 20)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_turning_the_head_moves_only_the_face_point():
    ahead = walking_body(0.0, 0.0, 0.3, 1.0)
    left = walking_body(0.0, 1.0, 0.3, 1.0)
    moved = np.abs(ahead - left).max(-1) > 1e-9
    assert moved.nonzero()[0].tolist() == [INDEX["face"]]


def test_body_is_left_right_correct():
    pts = walking_body(0.0, 0.0, 0.0, 1.0)
    assert pts[INDEX["left_shoulder"], 1] > 0 > pts[INDEX["right_shoulder"], 1]


def test_visible_points():
    assert visible_mask("dots").sum() == 0
    assert visible_mask("head").sum() == 2
    assert visible_mask("legs").sum() == 8
    assert visible_mask("body").sum() == 23


def test_unknown_robot_policy_is_refused():
    with pytest.raises(ValueError, match="unknown policy"):
        make_scenes(0, 2, policy="rude")
