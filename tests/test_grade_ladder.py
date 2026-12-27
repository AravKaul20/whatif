import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from grade_ladder import grade_ladder  # noqa: E402


def exam(five, one, old=(-0.2, -0.1, -0.2), bold=(0.5, 0.9), noise=0.02):
    """Made-up exam results where every model's true score is known."""
    rng = np.random.default_rng(0)
    true = rng.uniform(1, 2, 600)
    ladder = {1: one, 2: one, 3: one, 4: one, 5: five}
    want = {f"kinds{k}_{i}": (s, bold[0] if k == 5 else bold[1]) for k, five_of in ladder.items() for i, s in enumerate(five_of)}
    want |= {f"head_plan_seed{i}": (s, 0.8) for i, s in enumerate(old)} | {"knows the rules": (0.57, 1.0)}
    rows = []
    for name, (s, b) in want.items():
        wrong = true * (1 - s) + rng.normal(0, noise, 600)
        rows.append({"who": name, "score": float(1 - wrong.sum() / true.sum()), "boldness": b, "wrong": wrong.tolist(), "true": true.tolist()})
    return rows


def test_a_clear_pass():
    g = grade_ladder(exam([.2, .25, .2, .3, .2], [-.2] * 5))
    assert g["passed"] and g["variety helps"] and not g["humbler, not wiser"]
    assert np.isclose(g["steps"][5]["score"], 0.23, atol=0.01) and np.isclose(g["step 5 minus step 1"]["score"], 0.43, atol=0.01)


def test_one_bad_model_fails_it():
    g = grade_ladder(exam([.2, .2, .2, .2, -.15], [-.2] * 5))
    assert g["above zero"] and not g["all five beat chapter 1"] and not g["passed"] and g["humbler, not wiser"]


def test_not_clearly_above_zero_fails_it():
    g = grade_ladder(exam([.01] * 5, [-.2] * 5, noise=2.0))
    assert not g["above zero"] and not g["passed"]


def test_no_better_with_variety():
    g = grade_ladder(exam([-.05] * 5, [-.05] * 5))
    assert not g["variety helps"] and not g["passed"] and not g["humbler, not wiser"]
