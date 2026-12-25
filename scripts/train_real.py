"""Compare models on recordings of real people around a real robot.

    python scripts/train_real.py --scenes data/thor_magni.npz
    python scripts/train_real.py --scenes data/thor_magni_people.npz --pretrain
    python scripts/train_real.py --scenes data/thor_magni.npz --plant 0.6 --out results/planted.json
                                 # not a result about people: checks that we would find a known reaction
    (add --vary-plans to also let the robot stop or turn in the training scenes, and
     --plan-draws 10 --close-share 0.75 --steps 6500 --models dots for as much practice as in the toy world,
     and --straight to take away all real movement except the planted reaction)

The .npz file holds one row per scene:
    root, body, robot   as described in src/whatif/data.py
    day                 recording day. We test on whole days the model never saw
    run                 which recording the scene came from
    is_robot            True for the real robot, False for a person standing in
    scenario            optional. When there are several, each also gets its own results
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from whatif.data import Batch, ever_sees_robot, robot_stops, to_person_frame
from whatif.model import would_pass_close
from whatif.planted import step_aside, vary_plans, walk_straight
from whatif.scores import (crps_per_scene, imagined_change, paired_gain, path_error, reaction_score,
                           spread_ratio)
from whatif.toy import HISTORY
from whatif.training import fit

MODELS = {"dots, no plan": ("dots", False), "dots": ("dots", True),
          "head, no plan": ("head", False), "head": ("head", True)}
COMPARISONS = [("does the robot's plan help?", "dots, no plan", "dots"),
               ("does the head help forecasting?", "dots, no plan", "head, no plan"),
               ("does the head help once the plan is known?", "dots", "head")]
CLOSE = 1.5  # metres. Fixed before looking at any result, see docs/DECISIONS.md


@torch.no_grad()
def predict(model, batch, samples=16, seed=0):
    torch.manual_seed(seed)
    z = torch.randn(samples, len(batch), model.noise)
    device, parts = next(model.parameters()).device, []
    for i in torch.arange(len(batch)).split(500):
        part = batch[i]
        part = Batch(part.root.to(device), part.body.to(device), part.robot.to(device))
        parts.append(model.imagine(part, samples, z[:, i].to(device))[0].cpu())
    return torch.cat(parts, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pretrain", action="store_true", help="learn from people around people first")
    p.add_argument("--plant", type=float, default=0.0, metavar="METRES",
                   help="add a made-up reaction: people step this far aside for the robot")
    p.add_argument("--vary-plans", action="store_true",
                   help="with --plant: the robot also stops or turns, in training scenes only")
    p.add_argument("--straight", action="store_true",
                   help="with --plant: people walk perfectly straight, apart from the planted reaction")
    p.add_argument("--plan-draws", type=int, default=1, metavar="N",
                   help="with --vary-plans: draw N sets of plans and switch between them during training")
    p.add_argument("--close-share", type=float, default=0.0, metavar="SHARE",
                   help="draw this part of every training batch from close encounters only")
    p.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS), metavar="NAME")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("results/real.json"))
    args = p.parse_args()

    f = np.load(args.scenes)
    f = {k: f[k] for k in f.files}
    if args.vary_plans and not args.plant:
        raise SystemExit("--vary-plans needs --plant: real people never saw the made-up plans.")
    if args.plan_draws > 1 and not args.vary_plans:
        raise SystemExit("--plan-draws needs --vary-plans.")
    if args.straight:
        if not args.plant:
            raise SystemExit("--straight needs --plant: without it there is nothing left to predict.")
        f["root"] = walk_straight(f["root"]).astype(np.float32)
    models = {name: MODELS[name] for name in args.models}
    draws = []
    if args.plant:
        for k in range(args.plan_draws if args.vary_plans else 0):  # the same scenes, planted for the robot's new path
            robot = vary_plans(f["robot"], args.seed + 1000 * k)
            root = (f["root"] + step_aside(f["root"], robot, args.plant)).astype(np.float32)
            draw = to_person_frame(root, f["body"], robot)
            # A new plan changes neither the history nor the body, so one copy of the body will do.
            draws.append(Batch(draw.root, draws[0].body if draws else draw.body, draw.robot))
        # The rule is known, so we also know what everyone would do if the robot stopped.
        halted = f["robot"].copy()
        halted[:, HISTORY:] = halted[:, HISTORY - 1:HISTORY]
        if_stops = (f["root"] + step_aside(f["root"], halted, args.plant)).astype(np.float32)
        f["root"] = (f["root"] + step_aside(f["root"], f["robot"], args.plant)).astype(np.float32)
    data = to_person_frame(f["root"], f["body"], f["robot"])
    lessons = draws[0] if draws else data  # what we train on. Tests always use `data`
    moves = np.linalg.norm(f["robot"][:, -1] - f["robot"][:, 0], axis=-1) > 0.5
    graded = f["is_robot"] & moves  # always grade on the real robot, while it moves
    days = [d for d in np.unique(f["day"]) if graded[f["day"] == d].any()]
    if len(days) < 2:
        raise SystemExit("Need at least two recording days with a moving robot.")
    if args.plant and args.pretrain:
        raise SystemExit("--plant and --pretrain are not meant to be combined.")
    if args.pretrain and f["is_robot"].all():
        raise SystemExit("--pretrain needs people standing in: make_thor_scenes.py --stand-ins")
    print(f"{len(data)} scenes, {graded.sum()} with a moving robot, on {len(days)} days")

    scores, detail = {name: [] for name in models}, []
    runs, sees, scenarios, close, rows = [], [], [], [], []
    stops = {name: [] for name, (_, plan) in models.items() if plan}
    shifts, true_shift = {name: [] for name in stops}, []
    practised, true_practised = {name: [] for name in stops}, []
    for day in days:
        train = f["day"] != day
        people_idx = torch.as_tensor(np.flatnonzero(train & ~f["is_robot"]))
        train_idx = torch.as_tensor(np.flatnonzero(train & f["is_robot"] if args.pretrain else train))
        test_idx = torch.as_tensor(np.flatnonzero((f["day"] == day) & graded))
        test = data[test_idx]
        runs.append(np.unique(f["run"], return_inverse=True)[1][test_idx.numpy()])
        sees.append(ever_sees_robot(test))
        close.append(would_pass_close(test, CLOSE))
        rows.append(test_idx.numpy())
        if args.plant:  # same history, so the same person frame as in `test`
            i = test_idx.numpy()
            true_shift.append(to_person_frame(if_stops[i], f["body"][i], halted[i]).future_path - test.future_path)
            # Close encounters from the training days. A model that finds the reaction here but not
            # in the test scenes has learned it for these people only.
            known = train_idx[graded[train_idx.numpy()]]
            known = known[would_pass_close(data[known], CLOSE)]
            i = known.numpy()
            true_practised.append(to_person_frame(if_stops[i], f["body"][i], halted[i]).future_path
                                  - data[known].future_path)
        scenarios.append(f["scenario"][test_idx.numpy()] if "scenario" in f else np.full(len(test_idx), "all"))
        for name, (inputs, plan) in models.items():
            common = dict(steps=args.steps, seed=args.seed, device=args.device, log=None,
                          close_share=args.close_share)
            if args.pretrain:
                model = fit(lessons[people_idx], inputs, plan, **common)
                model = fit(lessons[train_idx], inputs, plan, lr=4e-4, model=model, **common)  # a tenth of the usual
            else:
                fresh = (lambda k: draws[k % len(draws)][train_idx]) if len(draws) > 1 else None
                model = fit(lessons[train_idx], inputs, plan, fresh=fresh, **common)
            pred = predict(model, test)
            scores[name].append(crps_per_scene(pred, test.future_path))
            seen = train_idx[graded[train_idx.numpy()]]  # memorising check, spread over every training day
            seen = lessons[seen[torch.linspace(0, len(seen) - 1, min(len(seen), 1000)).long()]]
            row = {"day": str(day), "model": name, "scenes": len(test),
                   "path_error_m": path_error(pred, test.future_path),
                   "crps": scores[name][-1].mean().item(),
                   "crps_on_training_scenes": crps_per_scene(predict(model, seen), seen.future_path).mean().item(),
                   "spread_ratio": spread_ratio(pred, test.future_path)}
            if plan:  # placebo: someone far away should not care if the robot stops
                halt = predict(model, robot_stops(test))
                change = imagined_change(pred, halt)
                shifts[name].append((halt - pred).mean(0))
                stops[name].append(change)
                if args.plant:
                    practised[name].append((predict(model, robot_stops(data[known]))
                                            - predict(model, data[known])).mean(0))
                gap = (test.robot[:, 9] - test.root[:, 9]).norm(dim=-1)
                for label, mask in (("near", gap < 3), ("far", gap > 6)):
                    row[f"change_if_robot_stops_{label}_m"] = change[mask].mean().item() if mask.any() else None
            detail.append(row)
            print(f"  day {day}  {name:14s} path error {row['path_error_m']:.3f} m  crps {row['crps']:.4f}"
                  f"  (training scenes {row['crps_on_training_scenes']:.4f})", flush=True)

    runs, sees, scenarios = np.concatenate(runs), torch.cat(sees), np.concatenate(scenarios)
    everyone, close = torch.ones_like(sees), torch.cat(close)
    questions = [(q, w, b, everyone) for q, w, b in COMPARISONS]
    # Someone who never sees the robot cannot react to it. If the plan "helps" for
    # them too, the model is reading the driver, not predicting a reaction.
    questions.append(("plan gain, robot never in view (want: about 0)", "dots, no plan", "dots", ~sees))
    # Most scenes need no reaction, which could hide a real one. So grade the scenes where the
    # plan would bring the robot close on their own. In all the others it should hardly matter.
    questions += [("close encounter: does the robot's plan help?", "dots, no plan", "dots", close),
                  ("close encounter: does the plan help, head seen?", "head, no plan", "head", close),
                  ("close encounter: does the head help, plan known?", "dots", "head", close),
                  ("not close: does the plan help? (want: about 0)", "dots, no plan", "dots", ~close),
                  ("not close: does the plan help, head seen? (about 0)", "head, no plan", "head", ~close)]
    # The people in one scenario may have been told to follow the robot. Mixed together,
    # that would look like a reaction, so show each scenario on its own as well.
    kinds = np.unique(scenarios)
    if len(kinds) > 1:
        questions += [(f"scenario {k}: {q}", w, b, who & torch.as_tensor(scenarios == k))
                      for k in kinds for q, w, b, who in questions]
    questions = [q for q in questions if q[1] in models and q[2] in models]
    summary = []
    for question, worse, better, who in questions:
        if len(np.unique(runs[who.numpy()])) < 2:
            print(f"{question:60s} too few scenes ({int(who.sum())})")
            continue
        gain, low, high = paired_gain(torch.cat(scores[worse])[who], torch.cat(scores[better])[who],
                                      runs[who.numpy()])
        summary.append({"question": question, "gain_percent": gain, "low": low, "high": high,
                        "scenes": int(who.sum())})
        print(f"{question:60s} {gain:+.1f}% (95% range {low:+.1f} to {high:+.1f})")
    stops = {name: torch.cat(change) for name, change in stops.items()}
    for kind in ["all", *(kinds if len(kinds) > 1 else [])]:
        who = everyone if kind == "all" else torch.as_tensor(scenarios == kind)
        for name, change in stops.items():
            near, rest = change[who & close].mean().item(), change[who & ~close].mean().item()
            summary.append({"question": f"scenario {kind}: path change if the robot stops, {name}",
                            "close_m": near, "not_close_m": rest, "scenes": int((who & close).sum())})
            print(f"scenario {kind}: path change if the robot stops, {name}: close {near:.3f} m, not close {rest:.3f} m")
    if args.plant:
        true_shift = torch.cat(true_shift)
        nothing = torch.zeros_like(true_shift)
        size = true_shift.norm(dim=-1).mean(-1)
        for kind in ["all", *(kinds if len(kinds) > 1 else [])]:
            who = everyone if kind == "all" else torch.as_tensor(scenarios == kind)
            near, rest = size[who & close].mean().item(), size[who & ~close].mean().item()
            summary.append({"question": f"scenario {kind}: TRUE path change if the robot stops",
                            "close_m": near, "not_close_m": rest, "scenes": int((who & close).sum())})
            print(f"scenario {kind}: TRUE path change if the robot stops: close {near:.3f} m, not close {rest:.3f} m")
            for name, shift in shifts.items():
                shift, m = torch.cat(shift), who & close
                score = reaction_score(nothing[None, m], shift[None, m], nothing[m], true_shift[m])
                summary.append({"question": f"scenario {kind}: reaction score in close encounters, {name}",
                                "reaction_score": score, "scenes": int(m.sum())})
                print(f"scenario {kind}: reaction score in close encounters, {name}: {score:.2f}")
        truth = torch.cat(true_practised)
        for name, shift in practised.items():
            shift, still = torch.cat(shift), torch.zeros_like(truth)
            score = reaction_score(still[None], shift[None], still, truth)
            summary.append({"question": f"reaction score in close encounters of the training days, {name}",
                            "reaction_score": score, "scenes": len(truth)})
            print(f"reaction score in close encounters of the training days, {name}: {score:.2f}")
    # With a planted reaction, also keep which way people moved, so that the score can be checked later.
    moved = {} if not args.plant else {"close shift TRUE": true_shift[close], **{
        f"close shift {name}": torch.cat(s)[close] for name, s in shifts.items()}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Every scene's score, so that a new question does not need new training. row = its place in the scenes file.
    np.savez_compressed(args.out.with_suffix(".npz"), row=np.concatenate(rows), sees=sees, close=close,
                        **{f"crps {name}": torch.cat(s) for name, s in scores.items()},
                        **{f"stops {name}": s for name, s in stops.items()}, **moved)
    args.out.write_text(json.dumps({"summary": summary, "detail": detail}, indent=1))


if __name__ == "__main__":
    main()
