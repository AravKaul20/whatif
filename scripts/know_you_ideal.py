"""Chapter 3, before any training: how much could anyone learn about a person by watching them first?

    python scripts/know_you_ideal.py 8        (the number of repeats, 120 people each, about 20 seconds)

An ideal observer knows the five rules of toy.py but not who it is facing. It keeps 250 guesses per person,
weighs them by how well they explain the meetings it has watched, and predicts the person's next reaction.
"""
import sys
from dataclasses import replace

import numpy as np

import whatif.toy as toy
from whatif.toy import FUTURE, HISTORY, KINDS, STEPS, robot_approach, robot_plan, sample_people, simulate

toy.walking_body = lambda *a: 0.0            # bodies are not needed here
N, P = 120, 250
H = HISTORY
rep = lambda x, k: np.repeat(x, k, 0)
def fresh(rng, who):                          # the same person on another day: new wobble and glances
    q = sample_people(rng, who.n, list(KINDS))
    return replace(who, wander=q.wander, glance=q.glance, head_noise=q.head_noise, phase=q.phase)
def scene(rng, who, plans):
    start, h, s = robot_approach(rng, who)
    return [np.concatenate([start, robot_plan(rng, who, start[:, -1], h, s)], 1) for _ in range(plans)]
walk = lambda who, robot: simulate(who, robot)[0]
def score(g, t): return 1 - ((g - t) ** 2).sum() / (t ** 2).sum()
def run(seed):
    rng = np.random.default_rng(seed)
    who = sample_people(rng, N, list(KINDS))
    ideas = sample_people(rng, N * P, list(KINDS))      # guesses at who this is
    ideas = replace(ideas, speed=rep(who.speed, P), wander=np.zeros((N * P, STEPS)))
    a, b = scene(rng, who, 2)
    true = (walk(who, b) - walk(who, a))[:, H:]
    guess = (walk(ideas, rep(b, P)) - walk(ideas, rep(a, P)))[:, H:].reshape(N, P, FUTURE, 2)
    logs = {k: np.zeros((N, P)) for k in (10, 20, 30)}
    def answer(L):
        w = np.exp(L - L.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
        return (w[:, :, None, None] * guess).sum(1), w
    out = {"nothing seen": score(answer(logs[10])[0], true)}
    out["only: noticed or not"] = score(answer(np.where(ideas.attentive.reshape(N, P) == who.attentive[:, None], 0., -1e9))[0], true)
    for m in range(1, 4):
        day = fresh(rng, who); r, = scene(rng, day, 1)
        seen, idea = walk(day, r), walk(ideas, rep(r, P)).reshape(N, P, STEPS, 2)
        for k in logs:
            at = H - 1 + np.arange(5, k + 1, 5)
            d = np.diff(np.concatenate([np.zeros((N, P, 1, 2)), idea[:, :, at] - seen[:, None, at]], 2), axis=2)
            logs[k] += -(d ** 2).sum((2, 3)) / (2 * .05 ** 2)
            g, w = answer(logs[k])
            out[f"{m} meeting(s), first {k/10:.0f} s"] = score(g, true)
            if k == 30:
                out[f"{m} meeting(s), stranger's"] = score(answer(np.roll(logs[k], 1, 0))[0], true)
    return out
rows = [run(600_000 + i) for i in range(int(sys.argv[1]))]
for k in rows[0]:
    v = np.array([r[k] for r in rows]); print(f"{k:28s} {v.mean():+.2f}  +- {v.std(ddof=1)/len(v)**.5:.2f}")
