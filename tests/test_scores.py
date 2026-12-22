import pytest
import torch

from whatif.scores import crps_per_scene, fair_crps, paired_gain, reaction_score, spread_ratio


def test_crps_matches_a_hand_calculation():
    # Guesses 0 and 2, truth 1: closeness = 1, spread term = (2 + 2) / (2 * 2 * 1) = 1.
    assert fair_crps(torch.tensor([[0.0], [2.0]]), torch.tensor([1.0])).item() == pytest.approx(0.0)
    # Guesses 0 and 0, truth 1: closeness = 1, no spread.
    assert fair_crps(torch.tensor([[0.0], [0.0]]), torch.tensor([1.0])).item() == pytest.approx(1.0)


def test_crps_prefers_honest_spread():
    torch.manual_seed(0)
    truth = torch.randn(20_000)
    score = {s: fair_crps(torch.randn(8, 20_000) * s, truth).item() for s in (0.3, 1.0, 3.0)}
    assert score[1.0] < score[0.3] and score[1.0] < score[3.0]


def test_spread_ratio_is_one_when_honest():
    torch.manual_seed(0)
    truth = torch.randn(50_000)
    assert spread_ratio(torch.randn(16, 50_000), truth) == pytest.approx(1.0, abs=0.02)
    assert spread_ratio(torch.randn(16, 50_000) * 0.3, truth) < 0.5


def test_reaction_score_landmarks():
    torch.manual_seed(0)
    a, b = torch.randn(10, 30, 2), torch.randn(10, 30, 2)
    assert reaction_score(a[None], b[None], a, b) == pytest.approx(1.0)
    assert reaction_score(a[None], a[None], a, b) == pytest.approx(0.0)
    assert reaction_score(b[None], a[None], a, b) == pytest.approx(-3.0)  # exactly backwards


def test_paired_gain_finds_a_real_gain_and_doubts_a_lucky_one():
    torch.manual_seed(0)
    groups = torch.arange(20).repeat_interleave(50)
    base = 1 + 0.1 * torch.randn(1000)
    gain, low, high = paired_gain(base, base * 0.9, groups)
    assert gain == pytest.approx(10, abs=0.1) and low > 9
    # One recording improves a lot, the rest get slightly worse: not convincing.
    lucky = torch.where(groups == 0, base * 0.3, base * 1.01)
    gain, low, high = paired_gain(base, lucky, groups)
    assert gain > 0 > low


def test_per_scene_crps_averages_to_the_whole():
    torch.manual_seed(0)
    samples, truth = torch.randn(4, 6, 30, 2), torch.randn(6, 30, 2)
    per_scene = crps_per_scene(samples, truth)
    assert per_scene.shape == (6,)
    assert per_scene.mean().item() == pytest.approx(fair_crps(samples, truth).item(), abs=1e-6)
