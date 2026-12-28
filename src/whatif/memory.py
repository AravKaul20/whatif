"""Chapter 3: models that remember earlier meetings with the same person."""
import torch

from .data import Batch, to_person_frame
from .model import ReactionModel
from .scores import reaction_score
from .toy import make_days
from .training import TEST_SEED, fit

MEETINGS = 3
DAYS = MEETINGS + 1


def people_over_days(seed, n, kinds=None):
    """n people with four scenes each, person by person, as one Batch of 4n scenes."""
    days = [to_person_frame(*day) for day in make_days(seed, n, DAYS, kinds=kinds)]
    return Batch(*(torch.stack([getattr(d, x) for d in days], 1).flatten(0, 1) for x in ("root", "body", "robot")))


def draw_with_memory(data, n):
    """n scenes, each with the person's other three days as memory. 0, 1, 2 or 3 of them may be used."""
    person = torch.randint(0, len(data) // DAYS, (n, 1))
    order = person * DAYS + torch.rand(n, DAYS).argsort(1)
    met = torch.arange(MEETINGS) < torch.randint(0, DAYS, (n, 1))
    return data[order[:, 0]], data[order[:, 1:]], met


def train_with_memory(seed=0, n_train=10_000, kinds=None, **kw):
    """Like training.train, with new people every 150 steps."""
    def fresh(k):
        return people_over_days(1000 * seed + k, n_train, kinds)
    data = fresh(0)
    torch.manual_seed(seed)
    model = ReactionModel("head", remembers=True).to(kw.get("device", "cpu"))
    model.learn_scale(data.body)
    return fit(data, seed=seed, fresh=fresh, model=model, draw=draw_with_memory, **kw)


@torch.no_grad()
def grade_with_memory(model, kinds=None, n_test=1000, samples=16, seed=TEST_SEED, device="cpu"):
    """Reaction score on new people of the practice world, by what the model remembers of them."""
    *earlier, a, b = (to_person_frame(*day).to(device) for day in make_days(seed, n_test, DAYS, 2, kinds))
    own = Batch(*(torch.stack([getattr(d, x) for d in earlier], 1) for x in ("root", "body", "robot")))
    stranger = own[torch.arange(n_test, device=device).roll(1)]
    torch.manual_seed(seed)
    z, out = torch.randn(samples, n_test, model.noise).to(device), {}
    for name, past, k in [*((str(k), own, k) for k in range(DAYS)), ("stranger", stranger, MEETINGS)]:
        met = (torch.arange(MEETINGS, device=device) < k).expand(n_test, -1)
        guess = [torch.cat([model.imagine(p[i], samples, z[:, i], past[i], met[i])[0]
                            for i in torch.arange(n_test, device=device).split(250)], 1) for p in (a, b)]
        out[name] = reaction_score(*guess, a.future_path, b.future_path)
    return out
