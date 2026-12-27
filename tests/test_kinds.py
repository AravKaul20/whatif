import numpy as np
import pytest

from whatif.toy import DT, HISTORY, KINDS, make_scenes

NAMES = list(KINDS)


def paths(kind, n=400, seed=0):
    """The same noticed people with the robot's plan, and the change against people of that kind who never noticed."""
    s = make_scenes(seed, n, plans=2, kinds=[kind])
    return s, s["attentive"]


@pytest.mark.parametrize("kind", NAMES)
def test_every_kind_can_be_rewound_and_only_reacts_if_it_noticed(kind):
    s, noticed = paths(kind)
    assert np.array_equal(s["root"][0][:, :HISTORY], s["root"][1][:, :HISTORY])
    change = np.abs(s["root"][0] - s["root"][1]).max((1, 2))
    assert change[~noticed].max() == 0
    assert (change[noticed] > 0.05).mean() > 0.3


@pytest.mark.parametrize("kind", NAMES)
def test_people_move_at_human_speeds(kind):
    pace = np.linalg.norm(np.diff(make_scenes(1, 400, kinds=[kind])["root"][0], axis=1), axis=-1) / DT
    assert pace.max() < 2.6 and pace.min() > 0.05


def test_each_kind_does_what_it_says():
    end, side = {}, {}
    for kind in NAMES:
        s, noticed = paths(kind, 2000)
        walked = s["root"][0][:, -1] - s["root"][0][:, HISTORY - 1]
        end[kind] = walked[noticed, 0].mean() - walked[~noticed, 0].mean()       # further along, or held back
        side[kind] = np.abs(walked[noticed, 1]).mean() - np.abs(walked[~noticed, 1]).mean()
    assert end["slower"] < -0.2 and end["hurrier"] > 0.2
    assert abs(side["slower"]) < 0.05 and abs(side["hurrier"]) < 0.05
    assert min(side["turner"], side["same-sider"]) > 0.2 and side["curious"] > 0.02


def test_a_mix_holds_only_the_kinds_asked_for():
    kinds = make_scenes(2, 500, kinds=["slower", "curious"])["kind"]
    assert set(kinds) == {NAMES.index("slower"), NAMES.index("curious")}


def test_the_ladder_uses_every_kind_equally_often():
    import sys
    from collections import Counter
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    from train_kinds import ladder
    models = ladder()
    assert len({m[0] for m in models}) == len({m[1] for m in models}) == 25
    for k in range(1, 6):
        step = [m[2] for m in models if len(m[2]) == k]
        assert len(step) == 5 and set(Counter(sum(step, [])).values()) == {k}
