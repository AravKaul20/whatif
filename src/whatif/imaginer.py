"""Lets the planner use a trained model to imagine people."""
from contextlib import nullcontext

import numpy as np
import torch

from .data import Batch, person_turn, to_person_frame
from .toy import FUTURE, HISTORY


def imagines_with(model, samples=8, seed=0, at_once=8192, memory=None):
    """An imaginer for planner.py. The model looks at one person at a time, so it cannot know that people
    avoid each other.

    Every path is imagined with the same dice rolls. Otherwise the planner would pick lucky rolls and not
    good paths.

    memory: (meetings, met) with one row per person, street by street, for a model that remembers.
    """
    device = next(model.parameters()).device
    memory = () if memory is None else tuple(x.to(device) for x in memory)
    fast = torch.autocast("cuda", torch.float16) if device.type == "cuda" else nullcontext()

    def imagine_from(street, people, robot, bodies):
        scenes, _, k, _ = people.shape
        one = scenes * k
        # One row per person. The model ignores the future, so the last frame just fills the space.
        hold = lambda x: np.concatenate([x, np.repeat(x[:, -1:], FUTURE, 1)], 1)
        root = hold(people.transpose(0, 2, 1, 3).reshape(one, HISTORY, 2))
        body = hold(np.stack(bodies, 2).reshape(one, HISTORY, -1, 3))
        past = hold(np.repeat(robot, k, 0))
        now, turn = person_turn(root, past)
        back, origin = (torch.as_tensor(x, dtype=torch.float32, device=device) for x in (turn, now))
        batch = to_person_frame(root, body, past)
        batch = Batch(batch.root.to(device), batch.body.to(device), batch.robot.to(device))
        dice = torch.Generator().manual_seed(seed * 100_000 + street.t)
        z = torch.randn(samples, one, model.noise, generator=dice).to(device)

        @torch.no_grad()
        def imagine(paths):
            tries = paths.shape[1]
            many = tries if model.use_plan else 1  # without the plan, every path gives the same people
            plan = np.repeat(paths[:, :many], k, 0) - now[:, None, None]  # (one, many, FUTURE, 2)
            plan = torch.as_tensor(np.einsum("nij,nmtj->nmti", turn, plan), dtype=torch.float32, device=device)
            who = torch.arange(one, device=device).repeat_interleave(many).repeat(samples)
            which = torch.arange(many, device=device).repeat(one * samples)
            roll = torch.arange(samples, device=device).repeat_interleave(one * many)
            out = []
            for part in torch.arange(len(who), device=device).split(at_once):
                w = who[part]
                full = torch.cat([batch.robot[w, :HISTORY], plan[w, which[part]]], 1)
                with fast:
                    path = model(Batch(batch.root[w], batch.body[w], full), z[roll[part], w], *(x[w] for x in memory))[0]
                out.append((path.float() @ back[w]) + origin[w, None])  # back to the street
            path = torch.cat(out).cpu().numpy().reshape(samples, scenes, k, many, FUTURE, 2).transpose(0, 1, 3, 4, 2, 5)
            return np.broadcast_to(path, (samples, scenes, tries, FUTURE, k, 2))
        return imagine
    return imagine_from
