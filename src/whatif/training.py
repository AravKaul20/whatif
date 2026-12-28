"""Train a model on the toy world and grade it on scenes it has never seen."""
import torch

from .data import to_person_frame
from .model import ReactionModel, constant_velocity, would_pass_close
from .scores import (fair_crps, imagined_change, path_error, reaction_score, spread_ratio)
from .toy import make_scenes

TEST_SEED = 10_000_000  # training seeds must stay below this
BODY_WEIGHT = 0.2  # the body has 69 numbers per frame, the path has 2. Keep the path in charge


def scenes(seed, n, policy="random", plans=1, kinds=None):
    """List of Batches, one per plan, plus who was attentive."""
    raw = make_scenes(seed, n, policy, plans, kinds)
    batches = [to_person_frame(raw["root"][k], raw["body"][k], raw["robot"][k])
               for k in range(plans)]
    return batches, torch.as_tensor(raw["attentive"])


def train(inputs="body", use_plan=True, policy="random", n_train=20_000, seed=0, kinds=None, **kw):
    """Train on the toy world, with new scenes every 150 steps so nothing is memorised.

    kinds: which kinds of people it meets, from toy.KINDS. None is the world of chapter 1.
    """
    def fresh(k):
        return scenes(1000 * seed + k, n_train, policy, kinds=kinds)[0][0]
    return fit(fresh(0), inputs, use_plan, seed=seed, fresh=fresh, **kw)


def pick_scenes(data, n, close=None, close_share=0.0):
    """Pick n training scenes at random. close: which ones are close encounters, to be picked more often."""
    idx = torch.randint(0, len(data), (n,))
    if close_share:
        extra = round(n * close_share)
        idx[:extra] = close[torch.randint(0, len(close), (extra,))]
    return idx


def fit(data, inputs="body", use_plan=True, steps=1500, batch_size=128, samples=2,
        lr=4e-3, seed=0, device="cpu", log=print, fresh=None, model=None, close_share=0.0, draw=None):
    """Train on any Batch of scenes, toy or real. Give it a model to continue training that one.

    close_share: this part of every batch is drawn from close encounters only. They are found from the
    first second and the robot's plan, never from what the person did next.
    draw: picks a batch and the earlier meetings that go with it. See memory.py.
    """
    torch.manual_seed(seed)
    if model is None:
        model = ReactionModel(inputs, use_plan).to(device)
        model.learn_scale(data.body)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    close = torch.nonzero(would_pass_close(data))[:, 0] if close_share else None
    for step in range(steps):
        if fresh and step and step % 150 == 0:
            data = fresh(step // 150)
            close = torch.nonzero(would_pass_close(data))[:, 0] if close_share else None
        past = ()
        if draw:
            batch, *past = (x.to(device) for x in draw(data, batch_size))
        else:
            batch = data[pick_scenes(data, batch_size, close, close_share)].to(device)
        path, body = model.imagine(batch, samples, None, *past)
        loss = (fair_crps(path, batch.future_path)
                + BODY_WEIGHT * fair_crps(body, batch.future_body))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if log and (step % 250 == 0 or step == steps - 1):
            log(f"  step {step:5d}  loss {loss.item():.4f}")
    return model.eval()


@torch.no_grad()
def grade(model, n_test=1000, samples=16, seed=TEST_SEED, device="cpu", kinds=None):
    """Grade on the same people replayed with two different random robot plans.

    Test plans are always random, whatever the model was trained on: we want to
    know what happens if the robot does something the operator would not do.
    model=None grades the constant-velocity baseline.
    """
    (a, b), attentive = scenes(seed, n_test, "random", 2, kinds)
    if model is None:
        pred_a, pred_b = constant_velocity(a), constant_velocity(b)
    else:
        torch.manual_seed(seed)
        z = torch.randn(samples, n_test, model.noise)
        parts = [[], []]
        for idx in torch.arange(n_test).split(500):
            for k, batch in enumerate((a, b)):
                part = batch[idx]
                part = type(part)(part.root.to(device), part.body.to(device), part.robot.to(device))
                parts[k].append(model.imagine(part, samples, z[:, idx].to(device))[0].cpu())
        pred_a, pred_b = torch.cat(parts[0], 1), torch.cat(parts[1], 1)

    change = imagined_change(pred_a, pred_b)
    return {
        "path_error_m": path_error(pred_a, a.future_path),
        "crps": fair_crps(pred_a, a.future_path).item() if len(pred_a) > 1 else None,
        "spread_ratio": spread_ratio(pred_a, a.future_path) if len(pred_a) > 1 else None,
        "reaction_score": reaction_score(pred_a, pred_b, a.future_path, b.future_path),
        "imagined_change_attentive_m": change[attentive].mean().item(),
        "imagined_change_inattentive_m": change[~attentive].mean().item(),
        "true_change_attentive_m": (b.future_path - a.future_path)[attentive].norm(dim=-1).mean().item(),
    }
