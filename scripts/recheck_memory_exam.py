"""A second, separate calculation of the chapter 3 exam, to catch mistakes in memory_exam.py.

    python scripts/recheck_memory_exam.py 4000000 600 cuda "runs/memory/memory_*.pt"

It shares only the simulator, the robot's random plans and the trained weights with the exam. The replay, the
change of viewpoint, the dice (32 rolls, full precision) and the ranges are its own. The table by kind of person
at the end was added after seeing the exam's result, to describe it. It is not part of the rule.
"""
import sys, json, glob; sys.path.insert(0, "scripts")
import numpy as np, torch
from reaction_exam import two_plans
from whatif.street import make_street
from whatif.data import Batch
from whatif.model import load
seed, S, K, ROLLS, dev = int(sys.argv[1]), int(sys.argv[2]), 7, 32, sys.argv[3]
def replay(st, path, n):          # positions and bodies of everyone, frames 0..n-1
    st = st.copy(); X, B = [], []
    for t in range(n):
        X.append(st.pos.copy()); B.append(st.body())
        v = (path[:, t] - path[:, t-1]) / .1 if t else np.zeros((len(path), 2))
        st.step(path[:, t], v)
    return np.array(X), np.array(B)          # (T, S, K, ...)
def frame(X, B, R):               # 40 frames of one person: put them at 0 and walking along +x at frame 9
    o = X[9]; d = o - X[4]
    if np.hypot(*d) < .05: d = R[9] - o
    u = d / np.hypot(*d); rot = np.array([[u[0], u[1]], [-u[1], u[0]]])
    b = B.copy(); b[..., :2] = B[..., :2] @ rot.T
    return (X - o) @ rot.T, b, (R - o) @ rot.T, rot, o
who = make_street(seed, S, K); A, Bp = two_plans("random", S, np.random.default_rng(seed))
XA, BA = replay(who, A, 56); XB, _ = replay(who, Bp, 56)
true = XB[26:56] - XA[26:56]                  # (30, S, K, 2)
near = np.hypot(*(XA[25] - A[:, None, 25]).transpose(2, 0, 1)) < 4
mem = {}
for day in range(1, 13):
    st = make_street(seed + day, S, K); r = (who.speed / st.speed)[..., None]; meet = st.goal - st.vel / st.speed[..., None] * 30
    st.pos = meet + (st.pos - meet) * r; st.vel = st.vel * r
    st.speed, st.kind, st.patience, st.push = who.speed.copy(), who.kind.copy(), who.patience.copy(), who.push.copy()
    P = two_plans("random", S, np.random.default_rng([seed, day]))[0]; X, B = replay(st, P, 56)
    for s in range(S):
        for k in range(K):
            if len(mem.setdefault((s, k), [])) < 3 and np.hypot(*(X[25, s, k] - P[s, 25])) < 4: mem[s, k].append(frame(X[16:56, s, k], B[16:56, s, k], P[s, 16:56])[:3])
use = [(s, k) for s in range(S) for k in range(K) if near[s, k] and len(mem[s, k]) == 3]; print("people", len(use), flush=True)
T = lambda x: torch.as_tensor(np.array(x), dtype=torch.float32, device=dev)
rows = []
for s, k in use:
    pa = np.concatenate([A[s, 16:26], A[s, 26:56]]); x = np.concatenate([XA[16:26, s, k], np.zeros((30, 2))]); b = np.concatenate([BA[16:26, s, k], np.zeros((30, 23, 3))])
    x, b, ra, rot, o = frame(x, b, pa); rows.append((x, b, ra, (np.concatenate([A[s, 16:26], Bp[s, 26:56]]) - o) @ rot.T, rot))
X, B, RA, RB, ROT = (T(c) for c in zip(*rows))
def memory(shift): 
    m = [mem[(s - shift) % S, k] for s, k in use]; m = [(q + q[:1] * 3)[:3] if q else None for q in m]
    keep = [q is not None for q in m]; f = next(q for q in m if q); m = [q or f for q in m]
    return Batch(*(T([[d[i] for d in q] for q in m]) for i in range(3))), torch.tensor([[len(mem[(s - shift) % S, k]) > j for j in range(3)] for s, k in use], device=dev)
own, omet = memory(0); other, smet = memory(1)
tru = T([true[:, s, k] for s, k in use]); street = np.array([s for s, _ in use])
rng = np.random.default_rng(123); pick = rng.integers(S, size=(4000, S)); out = {}
per = lambda e: np.bincount(street, e.sum((1, 2)).double().cpu().numpy(), S)
den = per(tru ** 2)
for f in sorted(glob.glob(sys.argv[4])):
    model = load(f, dev); g = torch.Generator().manual_seed(77)
    for name, m, met in (("0", own, omet & False), ("1", own, omet & torch.tensor([True, False, False], device=dev)), ("3", own, omet), ("stranger", other, smet)):
        acc = 0
        with torch.no_grad():
            for _ in range(ROLLS):
                z = torch.randn(len(use), 16, generator=g).to(dev)
                a, c = (torch.cat([model(Batch(X[i], B[i], R[i]), z[i], m[i], met[i])[0] for i in torch.arange(len(use), device=dev).split(1200)]) for R in (RA, RB)); acc = acc + (c - a) / ROLLS
        guess = acc @ ROT                    # back to the street
        out.setdefault(name, []).append(per((guess - tru) ** 2))
print("score per model")
for n, e in out.items():
    e = np.array(e); d = (1 - e[:, pick].sum(2) / den[pick].sum(1)).mean(0)
    print(f"{n:9s} {(1 - e.sum(1) / den.sum()).mean():+.3f} ({np.quantile(d,.025):+.3f} to {np.quantile(d,.975):+.3f})  ", np.round(1 - e.sum(1) / den.sum(), 3))
e, h = np.array(out["3"]), np.array(out["stranger"]); d = ((h - e)[:, pick].sum(2) / den[pick].sum(1)).mean(0); print("own - stranger", round(float(((h - e).sum(1) / den.sum()).mean()), 3), np.quantile(d, [.025, .975]).round(3))
# Afterwards, to describe what happened: by kind of person. Size of guess (b), direction (c), score.
kind = np.array([who.kind[s, k] for s, k in use]); sq = lambda x: (x ** 2).sum((1, 2)).cpu().numpy().astype(float); t2 = sq(tru)
print("mean true change, metres at 3 s:", [round(float(tru[torch.tensor(kind == q)][:, -1].norm(dim=-1).mean()), 2) for q in range(3)], "counts", np.bincount(kind))
for name, m, met in (("none", own, omet & False), ("own 3", own, omet), ("stranger", other, smet)):
    r = []
    for f in sorted(glob.glob(sys.argv[4])):
        model = load(f, dev); g = torch.Generator().manual_seed(5); acc = 0
        with torch.no_grad():
            for _ in range(16):
                z = torch.randn(len(use), 16, generator=g).to(dev)
                a, c = (torch.cat([model(Batch(X[i], B[i], R[i]), z[i], m[i], met[i])[0] for i in torch.arange(len(use), device=dev).split(1200)]) for R in (RA, RB)); acc = acc + (c - a) / 16
        gs = acc @ ROT; e2, g2, dot = sq(gs - tru), sq(gs), (gs * tru).sum((1, 2)).cpu().numpy()
        r.append([[(g2[kind == q].sum() / t2.sum()) ** .5, dot[kind == q].sum() / (g2[kind == q].sum() * t2[kind == q].sum()) ** .5, 1 - e2[kind == q].sum() / t2[kind == q].sum(), float(gs[torch.tensor(kind == q)][:, -1].norm(dim=-1).mean())] for q in range(3)])
    r = np.mean(r, 0); print(name.ljust(9), "  ".join(f"{n}: size at 3 s {v[3]:.2f} m, direction {v[1]:+.2f}, score {v[2]:+.2f}" for n, v in zip(("aside", "wait", "carry on"), r)))
