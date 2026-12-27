import numpy as np
import pytest
import torch

from whatif.data import Batch, check_scenes, ever_sees_robot, to_person_frame
from whatif.model import ReactionModel, constant_velocity
from whatif.toy import FUTURE, HISTORY, make_scenes
from whatif.training import scenes


def untrained(inputs="body", use_plan=True):
    """Random output weights, so every input that is wired in has an effect."""
    torch.manual_seed(0)
    model = ReactionModel(inputs, use_plan).eval()
    torch.nn.init.normal_(model.out[1].weight, std=0.1)
    return model


@pytest.fixture
def batch():
    return scenes(0, 8)[0][0]


def change(batch, **kw):
    return Batch(**{**dict(root=batch.root, body=batch.body, robot=batch.robot), **kw})


@torch.no_grad()
def test_people_cannot_react_to_a_plan_before_it_happens(batch):
    model, z = untrained(), torch.randn(8, 16)
    robot = batch.robot.clone()
    robot[:, HISTORY + 12:] += 5.0  # the plan changes only from future frame 12 on
    before, _ = model(batch, z)
    after, _ = model(change(batch, robot=robot), z)
    assert torch.allclose(before[:, :12], after[:, :12], atol=1e-5)
    assert not torch.allclose(before[:, 12:], after[:, 12:], atol=1e-3)


@torch.no_grad()
def test_the_model_never_sees_the_persons_future(batch):
    model, z = untrained(), torch.randn(8, 16)
    root, body = batch.root.clone(), batch.body.clone()
    root[:, HISTORY:] = 99.0
    body[:, HISTORY:] = 99.0
    assert torch.equal(model(batch, z)[0], model(change(batch, root=root, body=body), z)[0])


@torch.no_grad()
def test_dots_model_cannot_see_the_body(batch):
    z, body = torch.randn(8, 16), batch.body + torch.randn_like(batch.body)
    hidden, shown = untrained("dots"), untrained("body")
    assert torch.equal(hidden(batch, z)[0], hidden(change(batch, body=body), z)[0])
    assert not torch.allclose(shown(batch, z)[0], shown(change(batch, body=body), z)[0])


@torch.no_grad()
def test_no_plan_model_ignores_the_plan(batch):
    z, robot = torch.randn(8, 16), batch.robot.clone()
    robot[:, HISTORY:] += 3.0
    model = untrained(use_plan=False)
    assert torch.equal(model(batch, z)[0], model(change(batch, robot=robot), z)[0])


def test_body_does_not_leak_through_the_rotation():
    s = make_scenes(0, 20)
    a = to_person_frame(s["root"][0], s["body"][0], s["robot"][0])
    b = to_person_frame(s["root"][0], s["body"][0] * 0.5, s["robot"][0])
    assert torch.equal(a.root, b.root) and torch.equal(a.robot, b.robot)


def test_person_frame_puts_the_person_at_the_origin_walking_forward(batch):
    assert batch.root[:, HISTORY - 1].abs().max() < 1e-6
    back = batch.root[:, HISTORY - 6]
    assert (back[:, 0] < 0).all() and back[:, 1].abs().max() < 1e-5


@torch.no_grad()
def test_shapes_and_baseline(batch):
    path, body = untrained().imagine(batch, 5)
    assert path.shape == (5, 8, FUTURE, 2) and body.shape == (5, 8, FUTURE, 23, 3)
    assert constant_velocity(batch).shape == (1, 8, FUTURE, 2)


def test_bad_data_is_refused():
    s = make_scenes(0, 4)
    root, body, robot = s["root"][0], s["body"][0], s["robot"][0]
    with pytest.raises(ValueError, match="expected"):
        check_scenes(root[:, :20], body, robot)
    broken = root.copy()
    broken[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="missing"):
        check_scenes(broken, body, robot)
    with pytest.raises(ValueError, match="units"):
        check_scenes(root * 1000, body, robot)


def test_robot_behind_someones_back_is_out_of_view(batch):
    ahead, behind = batch.root + torch.tensor([3.0, 0.0]), batch.root - torch.tensor([3.0, 0.0])
    body = torch.zeros_like(batch.body)
    body[:, :, 22, 0] = 0.12  # everyone looks along +x
    assert ever_sees_robot(change(batch, robot=ahead, body=body)).all()
    assert not ever_sees_robot(change(batch, robot=behind, body=body)).any()


def test_a_saved_model_comes_back_the_same(tmp_path):
    from whatif.model import load, save
    from whatif.training import scenes, train
    model = train("head", use_plan=False, n_train=64, steps=3, batch_size=8, log=None)
    save(model, tmp_path / "model.pt")
    again = load(tmp_path / "model.pt")
    batch = scenes(5, 6)[0][0]
    z = torch.randn(4, 6, model.noise)
    assert again.config == model.config and not again.training
    for a, b in zip(model.imagine(batch, 4, z), again.imagine(batch, 4, z)):
        assert torch.equal(a, b)
