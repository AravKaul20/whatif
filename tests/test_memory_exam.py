import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from grade_memory import grade_memory  # noqa: E402
from memory_exam import AT, FIRST, another_street, as_memory, earlier_meetings, examine, of_kind, someone_elses, watch  # noqa: E402
from reaction_exam import NEAR, errors, two_plans  # noqa: E402

from whatif.data import Batch  # noqa: E402
from whatif.model import ReactionModel  # noqa: E402
from whatif.street import drive, make_street  # noqa: E402
from whatif.toy import HISTORY, STEPS  # noqa: E402


def test_the_same_people_on_another_street_still_arrive_on_time():
    who = make_street(1, 40, 3)
    there, plain = another_street(2, who), make_street(2, 40, 3)
    for same in ("speed", "kind", "patience", "push"):
        assert np.array_equal(getattr(there, same), getattr(who, same))
    assert np.allclose(np.linalg.norm(there.vel, axis=-1), who.speed)
    arrive = lambda s: np.linalg.norm(s.goal - s.pos, axis=-1) - 30
    assert np.allclose(arrive(there) / there.speed, arrive(plain) / plain.speed)
    assert (there.shown == 0).all() and not np.allclose(there.pos, who.pos)


def test_watching_records_what_really_happened():
    street = make_street(3, 5, 2)
    path = two_plans("random", 5, np.random.default_rng(0))[0]
    people, bodies = watch(street, path)
    assert people.shape == (5, 2, STEPS, 2) and bodies.shape == (5, 2, STEPS, 23, 3)
    assert np.allclose(people, drive(street, path)[:, FIRST:FIRST + STEPS].transpose(0, 2, 1, 3))


def test_everyone_remembered_came_near_and_a_stranger_is_someone_else():
    who = make_street(4, 6, 3)
    root, body, robot, count = earlier_meetings(who, 4)
    full = count == 3
    assert full.mean() > 0.9
    gap = np.linalg.norm(root[full][:, :, HISTORY - 1] - robot[full][:, :, HISTORY - 1], axis=-1)
    assert (gap < NEAR).all()
    own = as_memory(root, body, robot)
    other = someone_elses(own, 3)
    assert torch.equal(other.root[3:], own.root[:-3]) and torch.equal(other.robot[:3], own.robot[-3:])
    assert torch.allclose(own.root[:, :, HISTORY - 1], torch.zeros(18, 3, 2), atol=1e-5)


def test_without_a_memory_it_is_the_chapter_2_exam():
    torch.manual_seed(0)
    model = ReactionModel("head").eval()
    torch.nn.init.normal_(model.out[1].weight, std=0.05)
    rows = examine({"kinds5_0": model}, "random", 8, 12, 3, samples=16)
    guess = next(r for r in rows if r["who"] == "kinds5_0")
    assert guess["left out"] == 0 and guess["memory"] is None  # so both exams count the same people
    wrong, _, true, people = errors({"m": model}, "random", 8, 12, 3)
    assert guess["people"] == people and np.allclose(guess["true"], true) and np.allclose(guess["wrong"], wrong["m"], rtol=1e-4)


def test_swaps_by_kind():
    street = make_street(9, 20, 3)
    me = torch.arange(60)
    label = Batch(me, me, me)
    usable = np.ones((20, 3), bool)
    usable[0] = False
    kind = street.kind.ravel()
    for same in (True, False):
        pick = of_kind(label, street, same, usable, np.random.default_rng(0)).root.numpy()
        assert ((kind[pick] == kind) == same).all() and (pick // 3 != np.arange(60) // 3).all() and (pick >= 3).all()


def test_each_person_gets_their_own_memory():
    torch.manual_seed(0)
    model = ReactionModel("head", remembers=True).eval()
    torch.nn.init.normal_(model.out[1].weight, std=0.05)
    rows = {(r["memory"], r["meetings"]): r for r in examine({"memory_0": model}, "random", 6, 8, 3, samples=2) if r["memory"]}
    assert set(rows) == {("own", 0), ("own", 1), ("own", 2), ("own", 3), ("stranger", 3), ("same kind", 3), ("other kind", 3)}
    assert not np.allclose(rows["own", 3]["size"], rows["stranger", 3]["size"])


def made_up(own, stranger, none=(0, 0, 0, 0, 0), noise=0.02):
    rng = np.random.default_rng(0)
    true = rng.uniform(1, 2, 600)
    def row(who, memory, k, s):
        return {"who": who, "memory": memory, "meetings": k, "people": 9, "true": true.tolist(), "size": (true * 0.25).tolist(),
                "wrong": (true * (1 - s) + rng.normal(0, noise, 600)).tolist()}
    rows = [row("knows the rules", None, None, 0.57)]
    for i in range(5):
        rows += [row(f"memory_{i}", "own", k, s) for k, s in ((0, none[i]), (1, own[i]), (2, own[i]), (3, own[i]))]
        rows += [row(f"memory_{i}", "stranger", 3, stranger[i]), row(f"kinds5_{i}", None, None, -0.05),
                 row(f"memory_{i}", "same kind", 3, own[i]), row(f"memory_{i}", "other kind", 3, stranger[i])]
    return grade_memory(rows)


def test_the_rule():
    g = made_up([.5] * 5, [-.1] * 5)
    assert g["passed"] and g["verdict"] == "it learns who it is facing"
    assert np.isclose(g["groups"]["3 meetings"]["direction"], (0.5 + 0.25) / 1.0, atol=0.01)
    assert np.isclose(g["own minus stranger's"]["score"], 0.6, atol=0.01) and "kinds5" in g["groups"]
    g = made_up([.2] * 5, [-.1] * 5)
    assert g["passed"] and g["verdict"] == "it learns something about who it is facing"
    g = made_up([-.1] * 5, [-.3] * 5)
    assert not g["passed"] and g["verdict"] == "it can tell people apart, but not well enough to predict them"
    g = made_up([.2] * 5, [.1, .1, .1, .1, .3])      # one model likes the wrong memories better
    assert not g["passed"] and g["verdict"] == "watching someone first did not help with people from another world"
    g = made_up([.2] * 5, [.2] * 5, noise=1.0)
    assert not g["2. own beats stranger's"] and not g["passed"]
