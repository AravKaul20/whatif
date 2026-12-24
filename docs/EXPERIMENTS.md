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

**Setup.** 6,000 training steps, three random seeds, tested on 1,000 new scenes. Each scene is replayed with two random robot plans. Raw numbers are in `results/toy_long.json`.

![Reaction scores in the toy world](../results/toy_long.png)

The dots in the picture are the three seeds. Numbers in the table are averages over the seeds.

| Sees | Driver in training | Reaction score | Each seed | Best possible | Path error | Spread ratio | Change imagined: noticed / did not notice |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Head | Random | **0.39** | 0.38, 0.36, 0.43 | 0.72 | 0.073 m | 0.94 | 0.09 m / 0.03 m |
| Whole body | Random | 0.34 | 0.34, 0.36, 0.33 | 0.72 | 0.072 m | 0.89 | 0.09 m / 0.04 m |
| Path only | Random | 0.25 | 0.22, 0.27, 0.24 | 0.37 | 0.084 m | 0.98 | 0.07 m / 0.07 m |
| Path only, plan hidden | Random | 0 | 0, 0, 0 | 0 | 0.100 m | 0.96 | 0 / 0 |
| Head | Makes way | 0.16 | 0.15, 0.19, 0.15 | 0.72 | 0.082 m | 0.84 | 0.11 m / 0.08 m |
| Path only | Makes way | **0.04** | 0.03, 0.02, 0.07 | 0.37 | 0.088 m | 0.80 | 0.10 m / 0.10 m |
| "Everyone keeps walking" | None | 0 | | 0 | 0.088 m | None | 0 / 0 |

The true change was 0.16 m for people who had noticed the robot, and 0 for those who had not. `scripts/toy_limits.py` works out the best possible score.

**The gate passes.** The head model beats the path-only model on reactions with every seed, by 0.16, 0.09 and 0.18.

**What this shows**

- **The setup can find a clue we planted.** The head model imagines big changes for people who noticed the robot and small ones for people who did not. The path-only model cannot tell them apart.
- **A considerate driver ruins the training data.** With the path alone, the score falls from 0.25 to 0.04. The model also becomes overconfident, with a spread ratio of 0.80.
- **Seeing the head recovers only part of that:** 0.16, against 0.39 with a random driver.

**What this does not show**

- **Anything about real people.** The clue is in the toy because we put it there.
- **That the head alone is better than the whole body.** The head is ahead with two seeds and level with the third.
- **How much the scores depend on the test scenes.** All three seeds are graded on the same 1,000 scenes, so the spread between seeds only shows luck in training.
- **What these models can really do.** The head model still reaches only about half of the best possible score, and the path-only model about two thirds.

The model with the plan hidden still has a higher path error (0.100 m) than "everyone keeps walking" (0.088 m). We first blamed too little training, but three times more steps did not change it. One possible reason, not checked: most people walk straight on, so guessing exactly that is hard to beat on average distance, while an honest model spreads its guesses.

### The earlier, shorter run

2,000 steps and one seed, in `results/toy.json`. The order is the same, and every score rose a little. With one seed in the short run, the size of each rise is uncertain.

| Sees | Driver in training | 2,000 steps, one seed | 6,000 steps, three seeds |
| --- | --- | --- | --- |
| Head | Random | 0.32 | 0.39 |
| Whole body | Random | 0.29 | 0.34 |
| Path only | Random | 0.21 | 0.25 |
| Head | Makes way | 0.10 | 0.16 |
| Path only | Makes way | −0.01 | 0.04 |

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
