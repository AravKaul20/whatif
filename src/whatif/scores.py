"""How we grade the model. The formulas are explained in docs/CONCEPTS.md."""
import torch


def fair_crps(samples, truth):
    """Reward being close AND spreading out only as much as you are unsure.

    samples: (M, ...), truth: (...). Lower is better. Needs M >= 2.
    """
    return _crps(samples, truth).mean()


def crps_per_scene(samples, truth):
    """One CRPS per scene, for comparing two models on the same scenes."""
    return _crps(samples, truth).flatten(1).mean(1)


def _crps(samples, truth):
    m = samples.shape[0]
    close = (samples - truth).abs().mean(0)
    pairs = (samples[:, None] - samples[None]).abs().sum((0, 1))
    return close - pairs / (2 * m * (m - 1))


def path_error(samples, truth):
    """Average distance in metres between the average guess and what happened."""
    return (samples.mean(0) - truth).norm(dim=-1).mean().item()


def spread_ratio(samples, truth):
    """Spread divided by typical error. 1 = honest, below 1 = overconfident."""
    m = samples.shape[0]
    spread = (samples.var(0, unbiased=True).mean() * (m + 1) / m).sqrt()
    error = ((samples.mean(0) - truth) ** 2).mean().sqrt()
    return (spread / error).item()


def reaction_score(pred_a, pred_b, true_a, true_b):
    """Did the model predict how the person's path CHANGES between two plans?

    1 = perfect. 0 = no better than saying nobody ever reacts. Below 0 = worse
    than that. pred_*: (M, B, T, 2), made with the same z. true_*: (B, T, 2).
    """
    predicted = (pred_b - pred_a).mean(0)
    actual = true_b - true_a
    return (1 - ((predicted - actual) ** 2).sum() / (actual ** 2).sum()).item()


def imagined_change(pred_a, pred_b):
    """How far, in metres, the model thinks each person's path shifts. Shape (B,)."""
    return (pred_b - pred_a).mean(0).norm(dim=-1).mean(-1)


def paired_gain(worse, better, groups, draws=2000, seed=0):
    """How much lower is the second model's score, and could it be luck?

    worse, better: one score per scene. groups: which recording each scene came
    from. Neighbouring scenes overlap, so we resample whole recordings, not
    scenes. Returns (percent gain, low, high): a 95% range.
    """
    groups, ids = torch.unique(torch.as_tensor(groups), return_inverse=True)
    k = len(groups)
    if k < 2:
        raise ValueError("need at least two recordings to judge luck")
    sums = torch.stack([torch.zeros(k, dtype=torch.float64).index_add_(0, ids, x.double())
                        for x in (worse, better)])
    pick = torch.randint(0, k, (draws, k), generator=torch.Generator().manual_seed(seed))
    drawn = sums[:, pick].sum(-1)
    gain = 100 * (1 - drawn[1] / drawn[0])
    total = sums.sum(-1)
    return ((100 * (1 - total[1] / total[0])).item(),
            gain.quantile(0.025).item(), gain.quantile(0.975).item())
