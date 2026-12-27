import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from reaction_exam import AT, errors, score, two_plans  # noqa: E402

from whatif.model import ReactionModel  # noqa: E402
from whatif.scores import reaction_score  # noqa: E402


def test_the_two_plans_share_the_past():
    for kind in ("random", "go or stop"):
        a, b = two_plans(kind, 5, np.random.default_rng(0))
        assert np.allclose(a[:, :AT + 1], b[:, :AT + 1]) and not np.allclose(a, b)
        assert np.linalg.norm(np.diff(a, axis=1), axis=-1).max() < 0.2  # no jump where they split


def test_someone_who_says_nobody_reacts_scores_zero():
    model = ReactionModel("head", use_plan=False)  # imagines the same people whatever the plan
    wrong, size, true, n = errors({"m": model}, "random", 1, 30, 3)
    assert size["m"].sum() < 1e-6 < size["knows the rules"].sum()
    assert n > 0 and abs(score(wrong["m"], true)[0]) < 1e-6
    assert score(wrong["knows the rules"], true)[0] > 0


def test_it_is_the_stage_0_score():
    g = torch.Generator().manual_seed(0)
    pred, true = torch.randn(6, 30, 2, generator=g), torch.randn(6, 30, 2, generator=g)
    zero = torch.zeros(6, 30, 2)
    ours = score(((pred - true) ** 2).sum((1, 2)).numpy(), (true ** 2).sum((1, 2)).numpy())[0]
    assert np.isclose(ours, reaction_score(zero[None], pred[None], zero, true), atol=1e-5)
