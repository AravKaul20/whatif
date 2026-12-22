# Working on WhatIf

Read `docs/ROADMAP.md` for the current stage, then the matching file in `docs/plans/`.

## Commands

```bash
pytest                                   # run before and after every change
python scripts/train_toy.py --steps 300  # quick check that training still works
python scripts/run_toy_grid.py           # the full toy comparison, slow on a CPU
python scripts/train_real.py --scenes data/thor_magni.npz
```

On a new machine, run `nvidia-smi` first and check that `torch.cuda.is_available()` is true.

## Working with Arav

- He is new to machine learning theory. Explain each new idea in plain words the first time it comes up, with the working shown. Do not quiz him.
- Write equations in LaTeX.
- Never add Claude as a co-author or add any Claude attribution to commits or pull requests.
- Work only inside this folder.

## Rules that protect the result

Breaking one of these can produce a good-looking number that is wrong.

1. **No future in the history.** Resampling and smoothing use past samples only.
2. **The prediction at frame t uses the robot only up to frame t.** `tests/test_model.py` checks this. Do not relax the causal mask.
3. **The person's frame of reference comes from their path, never their body.** Otherwise the dots model learns about the body indirectly.
4. **Test on whole recording days.** The same people appear in many recordings, and neighbouring scenes overlap.
5. **Compare plans using the same z.** Otherwise you measure random noise, not a reaction.
6. **Never report best-of-K error on its own.** It rewards one lucky guess.
7. **A toy result is never evidence about people.** The toy world plants its own clue.
8. **Do not grade the planner inside the world its model was trained on.**
9. **Datasets stay in `data/`, which git ignores.** Several forbid sharing copies.

## When a stage ends

Fill in its results in `docs/EXPERIMENTS.md`, including the ones that went badly. Then check them against the gate in `docs/ROADMAP.md`. If the gate fails, stop and talk to Arav before starting the next stage.
