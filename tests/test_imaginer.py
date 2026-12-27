import numpy as np
import torch

from whatif.imaginer import imagines_with
from whatif.model import ReactionModel
from whatif.planner import keeps_walking
from whatif.street import make_street
from whatif.toy import DT, FUTURE, HISTORY


def watch(scenes=4, robot_speed=0.5):
    """Everything seen during the first second, with the robot driving slowly along +x."""
    street = make_street(0, scenes, people=3)
    robot = np.zeros((scenes, HISTORY, 2))
    robot[..., 0] = np.arange(HISTORY) * DT * robot_speed
    people, bodies = [], []
    for t in range(HISTORY):
        people.append(street.pos), bodies.append(street.body())
        if t < HISTORY - 1:
            street.step(robot[:, t], np.tile([robot_speed, 0.0], (scenes, 1)))
    return street, np.stack(people, 1), robot, bodies


def some_model(use_plan=True):
    """Untrained, but no longer predicting "keep walking" for everyone."""
    torch.manual_seed(0)
    model = ReactionModel("head", use_plan)
    torch.nn.init.normal_(model.out[1].weight, std=0.05)
    return model.eval()


def some_paths(robot, tries=5):
    steps = np.random.default_rng(0).uniform(-0.05, 0.12, (len(robot), tries, FUTURE, 2))
    return robot[:, None, -1:] + np.cumsum(steps, 2)


def test_an_untrained_model_says_everyone_keeps_walking():
    """It starts from "keep walking", so any slip in frames, turning or people's order shows up here."""
    seen = watch()
    paths = some_paths(seen[2])
    futures = imagines_with(ReactionModel("head").eval(), samples=2)(*seen)(paths)
    assert futures.shape == (2, 4, 5, FUTURE, 3, 2)
    assert np.allclose(futures, keeps_walking(*seen)(paths), atol=1e-4)


def test_the_same_path_gives_the_same_futures_and_a_change_only_shows_afterwards():
    seen = watch()
    paths = some_paths(seen[2])
    paths[:, 1] = paths[:, 0]
    paths[:, 2] = paths[:, 0]
    paths[:, 2, 12:] += 1.0
    futures = imagines_with(some_model(), samples=3)(*seen)(paths)
    assert np.allclose(futures[:, :, 0], futures[:, :, 1], atol=1e-5)
    assert np.allclose(futures[:, :, 0, :12], futures[:, :, 2, :12], atol=1e-5)
    assert np.abs(futures[:, :, 0, 12:] - futures[:, :, 2, 12:]).max() > 1e-3


def test_without_the_plan_every_path_gives_the_same_people():
    seen = watch()
    futures = imagines_with(some_model(use_plan=False), samples=3)(*seen)(some_paths(seen[2]))
    assert futures.shape == (3, 4, 5, FUTURE, 3, 2) and np.allclose(futures, futures[:, :, :1])


def test_turning_the_whole_street_turns_the_answer():
    street, people, robot, bodies = watch()
    paths = some_paths(robot)
    spin = np.array([[0.0, -1.0], [1.0, 0.0]])  # a quarter turn
    turned = [np.concatenate([b[..., :2] @ spin.T, b[..., 2:]], -1) for b in bodies]
    ask = imagines_with(some_model(), samples=2)
    here = ask(street, people, robot, bodies)(paths)
    there = ask(street, people @ spin.T, robot @ spin.T, turned)(paths @ spin.T)
    assert np.allclose(here @ spin.T, there, atol=1e-3)
