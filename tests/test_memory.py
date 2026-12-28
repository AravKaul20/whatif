import numpy as np
import pytest
import torch

from whatif.data import Batch
from whatif.memory import DAYS, MEETINGS, draw_with_memory, grade_with_memory, people_over_days, train_with_memory
from whatif.model import ReactionModel, load, save
from whatif.toy import HISTORY, KINDS, another_day, make_days, sample_people


def untrained(remembers=True):
    torch.manual_seed(0)
    model = ReactionModel("head", remembers=remembers).eval()
    torch.nn.init.normal_(model.out[1].weight, std=0.1)
    return model


@pytest.fixture(scope="module")
def drawn():
    torch.manual_seed(1)
    batch, meetings, _ = draw_with_memory(people_over_days(5, 12, list(KINDS)), 8)
    return batch, meetings


def met(k):
    return (torch.arange(MEETINGS) < k).expand(8, -1)


def test_another_day_keeps_the_person_and_changes_the_day():
    rng = np.random.default_rng(0)
    who = sample_people(rng, 50, list(KINDS))
    later = another_day(rng, who)
    for same in ("speed", "attentive", "side", "kind", "comfort", "look_ahead", "strength"):
        assert np.array_equal(getattr(who, same), getattr(later, same))
    for new in ("wander", "glance", "head_noise", "phase"):
        assert not np.array_equal(getattr(who, new), getattr(later, new))


def test_the_last_day_is_one_moment_replayed():
    *earlier, a, b = make_days(3, 20, DAYS, 2, list(KINDS))
    assert len(earlier) == MEETINGS
    for x, y in zip(a, b):
        assert np.array_equal(x[:, :HISTORY], y[:, :HISTORY])
    assert not np.allclose(a[2], b[2]) and not np.allclose(earlier[0][0], a[0])


def test_the_memory_belongs_to_the_same_person_and_never_holds_todays_answer():
    people = torch.arange(10).repeat_interleave(DAYS)
    day = torch.arange(DAYS).repeat(10)
    data = Batch(people, day, people)
    now, past, seen = draw_with_memory(data, 500)
    assert (past.root == now.root[:, None]).all()                     # the same person
    assert (past.body != now.body[:, None]).all()                     # never today
    assert set(seen.sum(1).tolist()) == {0, 1, 2, 3}


@torch.no_grad()
def test_empty_places_are_ignored_and_filled_ones_are_not(drawn):
    batch, meetings = drawn
    model, z = untrained(), torch.randn(8, 16)
    junk = Batch(meetings.root + 7, meetings.body - 3, meetings.robot * 5)
    for k in range(DAYS):
        mixed = Batch(*(torch.cat([a[:, :k], b[:, k:]], 1) for a, b in
                        ((meetings.root, junk.root), (meetings.body, junk.body), (meetings.robot, junk.robot))))
        assert torch.allclose(model(batch, z, meetings, met(k))[0], model(batch, z, mixed, met(k))[0], atol=1e-5)
    assert torch.allclose(model(batch, z)[0], model(batch, z, meetings, met(0))[0], atol=1e-5)
    for k in range(MEETINGS):
        assert not torch.allclose(model(batch, z, meetings, met(k))[0], model(batch, z, meetings, met(k + 1))[0], atol=1e-3)


@torch.no_grad()
def test_the_order_of_the_meetings_does_not_matter(drawn):
    batch, meetings = drawn
    model, z = untrained(), torch.randn(8, 16)
    shuffled = Batch(*(x[:, [2, 0, 1]] for x in (meetings.root, meetings.body, meetings.robot)))
    assert torch.allclose(model(batch, z, meetings, met(3))[0], model(batch, z, shuffled, met(3))[0], atol=1e-5)


@torch.no_grad()
def test_with_a_memory_nobody_reacts_to_a_plan_before_it_happens(drawn):
    batch, meetings = drawn
    model, z = untrained(), torch.randn(8, 16)
    root, body, robot = batch.root.clone(), batch.body.clone(), batch.robot.clone()
    root[:, HISTORY:], body[:, HISTORY:] = 99.0, 99.0        # what they really did next must not matter
    robot[:, HISTORY + 12:] += 5.0
    before = model(batch, z, meetings, met(3))[0]
    after = model(Batch(root, body, robot), z, meetings, met(3))[0]
    assert torch.allclose(before[:, :12], after[:, :12], atol=1e-5)
    assert not torch.allclose(before[:, 12:], after[:, 12:], atol=1e-3)


def test_models_with_and_without_a_memory_can_be_saved(tmp_path):
    for remembers in (False, True):
        model = untrained(remembers)
        save(model, tmp_path / "m.pt")
        again = load(tmp_path / "m.pt")
        assert again.remembers == remembers and ("remembers" in again.config) == remembers


def test_training_with_a_memory_runs():
    model = train_with_memory(seed=1, n_train=64, kinds=list(KINDS), steps=3, batch_size=8, log=None)
    out = grade_with_memory(model, list(KINDS), n_test=16, samples=2)
    assert list(out) == ["0", "1", "2", "3", "stranger"] and all(np.isfinite(v) for v in out.values())
