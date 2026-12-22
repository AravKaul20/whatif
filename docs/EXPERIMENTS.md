# Experiments

## How everything is graded

| Number | Question it answers | Good |
| --- | --- | --- |
| **Reaction score** | When the plan changes, does the model predict how the path changes? | Close to 1. 0 means no better than "nobody reacts" |
| CRPS | Are the imagined futures close, and honestly spread? | Lower |
| Spread ratio | Is the model as unsure as it should be? | Close to 1 |
| Path error | How far off is the average guess, in metres? | Lower |

[CONCEPTS.md](CONCEPTS.md) explains the formulas.

**Rules**

- Every model has the same size, training and targets. Only what it sees differs.
- Repeat with at least three seeds before believing a difference.
- On real data, resample whole recordings when judging luck, because neighbouring scenes overlap.
- Write down every result, including the bad ones.

## Stage 0: the toy world

**Setup.** 2,000 training steps, one random seed, tested on 1,000 new scenes. Each scene is replayed with two random robot plans. Raw numbers are in `results/toy.json`.

![Reaction scores in the toy world](../results/toy.png)

| Sees | Driver in training | Reaction score | Best possible | Path error | Spread ratio | Change imagined: noticed / did not notice |
| --- | --- | --- | --- | --- | --- | --- |
| Head | Random | **0.32** | 0.72 | 0.077 m | 0.96 | 0.09 m / 0.04 m |
| Whole body | Random | 0.29 | 0.72 | 0.076 m | 0.92 | 0.10 m / 0.04 m |
| Path only | Random | 0.21 | 0.37 | 0.086 m | 0.97 | 0.07 m / 0.07 m |
| Path only, plan hidden | Random | 0 | 0 | 0.098 m | 0.91 | 0 / 0 |
| Head | Makes way | 0.10 | 0.72 | 0.084 m | 0.81 | 0.11 m / 0.08 m |
| Path only | Makes way | **−0.01** | 0.37 | 0.092 m | 0.76 | 0.10 m / 0.10 m |
| "Everyone keeps walking" | None | 0 | 0 | 0.088 m | None | 0 / 0 |

The true change was 0.16 m for people who had noticed the robot, and 0 for those who had not. `scripts/toy_limits.py` works out the best possible score.

**What this shows**

- **The setup can find a clue we planted.** The head model imagines big changes for people who noticed the robot and small ones for people who did not. The path-only model cannot tell them apart.
- **A considerate driver ruins the training data.** With the path alone, the score falls from 0.21 to −0.01. The model also becomes overconfident, with a spread ratio of 0.76.
- **Seeing the head recovers only part of that:** 0.10, against 0.32 with a random driver.

**What this does not show**

- **Anything about real people.** The clue is in the toy because we put it there.
- **A settled ranking.** There is one seed so far, and head against whole body is too close to call.
- **What these models can really do.** They reach about half of the best possible score. Longer training on a GPU is the first thing to try.

The model with the plan hidden has a slightly higher path error than "everyone keeps walking". That is another sign that 2,000 steps is too few.

### Problems found on the way

Each of these gave a plausible number that was wrong or misleading.

| Problem | How it showed up | Fix |
| --- | --- | --- |
| Paths already revealed who had noticed the robot | Path-only scored above the best possible for guessing | Nobody moves aside until after the prediction starts |
| Head movement was tiny next to the other inputs | Head scored the same as path-only | Rescale every body coordinate |
| The body took over the training loss | Reaction score rose very slowly | Give the body a weight of 0.2 |
| The model could not tell frames apart early in training | Same | Start the frame signal at a useful size |

Comparing against the best possible score is what showed something was wrong. Do it for every new toy setup.

## Stage 1: real people, real robot

Not run yet. Copy the numbers from the `results/real*.json` files.

| Question | Gain | 95% range | Scenes |
| --- | --- | --- | --- |
| Does the robot's plan help? | | | |
| Does the head help forecasting? | | | |
| Does the head help once the plan is known? | | | |
| Placebo: plan gain when the robot is never in view | | | |

**Where H1 stands:**

**Where H2 stands:**

**Strongest reason to doubt both:**
