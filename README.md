# WhatIf

**A robot that asks "if I go this way, what will you do?" before it moves.**

WhatIf predicts how the people around a robot will react to a plan the robot has not carried out yet. It imagines several possible futures for each plan and says how sure it is. A planner can then pick the plan with the best futures.

$$p(\text{what people do next} \mid \text{what just happened},\ \text{the robot's plan})$$

## The idea being tested

Your legs tell a robot where you are going. Your head may tell it whether you have noticed it. Someone who has not noticed the robot will not make way for it, whatever the robot does.

So the project asks two things:

1. When the robot changes its plan, can a model predict how each person's path **changes**?
2. Does seeing the head and body help with that?

[docs/RESEARCH.md](docs/RESEARCH.md) covers what is already known and what is still open.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows. On Mac or Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest
python scripts/train_toy.py --inputs head
```

The install picks up a CPU build of PyTorch on some systems. For an NVIDIA GPU, install PyTorch first with the command from [pytorch.org](https://pytorch.org/get-started/locally/).

## Where things are

| Path | What it holds |
| --- | --- |
| `docs/RESEARCH.md` | The question, prior work, and what would prove the idea wrong |
| `docs/ROADMAP.md` | The five stages and the test each one has to pass |
| `docs/EXPERIMENTS.md` | Exact comparisons, grading rules, and results so far |
| `docs/DATA.md` | Datasets, licences, and known problems |
| `docs/CONCEPTS.md` | The ideas you need, in the order you need them |
| `docs/DECISIONS.md` | Choices made and why |
| `docs/plans/` | Step-by-step build plan for the current stage |
| `src/whatif/` | The code |
| `scripts/` | Things you run |

## Status

Stage 0 is done: a toy world, a model, and grading. The model that sees the head beat the one that sees only the path with all three seeds. Stage 1, real people around a real robot, has not passed its gate: seeing the head improves predictions by about 6%, but the robot's plan does not reliably help. A simple count does show that people make room for the robot, but not that they respond when it changes course. Stage 1 is closed with that result. Stage 2, a planner tested in simulation, has started: see [its plan](docs/plans/stage-2-the-robot-plans.md).
