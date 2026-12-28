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

**Setup.** THÖR-MAGNI, 1,500 training steps, three random seeds. Each of the five recording days is held out in turn. Graded on 12,257 scenes where the robot moves: 8,146 from Scenario 3 and 4,111 from Scenario 4. Raw numbers are in `results/real.json`, `results/real_seed1.json` and `results/real_seed2.json`.

Gain means how much lower the CRPS is. The 95% range covers luck in which recordings we have. Luck in training shows as the difference between seeds.

| Question | Seed 0 | Seed 1 | Seed 2 | Average |
| --- | --- | --- | --- | --- |
| Does the robot's plan help? | +0.8% (−0.6 to +2.3) | +0.8% (+0.2 to +1.4) | +1.3% (+0.4 to +2.2) | +1.0% |
| Does the head help forecasting? | +5.8% (+4.1 to +7.4) | +6.1% (+4.9 to +7.2) | +6.7% (+5.2 to +8.0) | **+6.2%** |
| Does the head help once the plan is known? | +6.0% (+4.7 to +7.1) | +5.5% (+4.0 to +6.8) | +6.4% (+4.7 to +7.9) | **+6.0%** |
| Placebo: plan gain when the robot is never in view (1,851 scenes) | +2.0% (−0.5 to +4.4) | +0.4% (−1.2 to +1.9) | +1.5% (−0.4 to +3.2) | +1.3% |

Each scenario on its own, averaged over the seeds:

| Question | Scenario 3 | Scenario 4 |
| --- | --- | --- |
| Does the robot's plan help? | +1.3% | +0.3% (−1.3, +1.0, +1.3) |
| Does the head help forecasting? | +7.4% | +3.8% |
| Does the head help once the plan is known? | +7.0% | +3.9% |
| Placebo: robot never in view | +1.8% | +0.2% |

| Sees | Path error | CRPS | Spread ratio | Path change if the robot stops: under 3 m away / over 6 m away |
| --- | --- | --- | --- | --- |
| Path only, plan hidden | 0.429 m | 0.189 | 0.95 | |
| Path only | 0.427 m | 0.188 | 0.95 | 2.1 cm / 1.8 cm |
| Head, plan hidden | 0.404 m | 0.178 | 0.94 | |
| Head | 0.401 m | 0.176 | 0.94 | 1.8 cm / 1.9 cm |

**What this shows**

- **Seeing the head helps predict where real people walk.** The gain is above zero on all five days with every seed.
- **The robot's plan barely helps, and the placebo checks fail.** The gain is about 1%, its sign flips on 4 of the 15 day-and-seed pairs, and it is just as large for people who never see the robot. If the robot stops, the model moves far-away people as much as near ones. So the small gain is not evidence of a predicted reaction.

**What this does not show**

- **That people ignore the robot.** They seldom had to react: in Scenario 3 the robot came within 1 m of someone in 1% of scenes, and within 2 m in 21%. The model may have had too few examples to learn from.
- **That the head matters for reactions.** With the plan known, the head helps as much as it does without it. That fits plain forecasting.

**Learning by heart.** The "training scenes" column in these files came from two recordings on a single day, because the script took the first 1,000 scenes. Days differ in difficulty, so that column cannot be compared with the test day. The script now spreads the sample over every training day. As a better test, we halved the steps to 750 and compared on 13 May only, with three seeds: every model got 1 to 6% worse on that unseen day. So 1,500 steps, the setting chosen beforehand, stays. No day had to be left out, because nothing was tuned.

### After pretraining on people around people

**Setup.** Each model first trains for 1,500 steps on 83,212 scenes where another person stands in for the robot, then for 1,500 more on the same robot scenes as before, at a tenth of the learning rate. The test day is left out of both. Pairs who walk together are left out too (see [DATA.md](DATA.md)). Grading is unchanged. Raw numbers are in `results/real_pretrained_seed0.json` to `seed2.json`.

| Question | Seed 0 | Seed 1 | Seed 2 | Average | Average before |
| --- | --- | --- | --- | --- | --- |
| Does the robot's plan help? | −0.5% (−1.1 to +0.2) | +2.0% (+1.0 to +3.0) | −1.5% (−2.4 to −0.6) | **0.0%** | +1.0% |
| Does the head help forecasting? | +5.9% (+4.4 to +7.2) | +5.7% (+4.0 to +7.3) | +6.2% (+4.7 to +7.7) | **+6.0%** | +6.2% |
| Does the head help once the plan is known? | +6.0% (+4.4 to +7.4) | +4.9% (+3.4 to +6.2) | +6.8% (+5.3 to +8.1) | **+5.9%** | +6.0% |
| Placebo: plan gain when the robot is never in view | −0.9% (−2.3 to +0.3) | +1.8% (−0.7 to +4.2) | −0.9% (−2.0 to +0.3) | 0.0% | +1.3% |

| Question, averaged over the seeds | Scenario 3 | Scenario 4 |
| --- | --- | --- |
| Does the robot's plan help? | +0.8% (+0.2, +2.8, −0.6) | −1.6% (−1.8, +0.3, −3.3) |
| Does the head help forecasting? | +7.4% | +3.0% |
| Does the head help once the plan is known? | +6.7% | +4.3% |
| Placebo: robot never in view | +0.9% (−0.9, +3.8, −0.3) | −1.7% |

| Sees | Path error | CRPS | Spread ratio | Path change if the robot stops: under 3 m away / over 6 m away |
| --- | --- | --- | --- | --- |
| Path only, plan hidden | 0.421 m | 0.185 | 0.98 | |
| Path only | 0.421 m | 0.185 | 0.97 | 1.8 cm / 2.0 cm |
| Head, plan hidden | 0.397 m | 0.174 | 0.96 | |
| Head | 0.397 m | 0.174 | 0.96 | 1.4 cm / 1.6 cm |

**What this shows**

- **Pretraining did not teach the models to react to the robot.** The plan's gain averages zero. One seed says it helps and another says it hurts, each with a 95% range that leaves out zero. So luck in training is bigger than any effect of the plan.
- **The one good seed fails its placebo.** In seed 1, people who never see the robot gain as much as everyone else.
- **Distance still makes no difference.** If the robot stops, far-away people move as much as near ones.
- **The head result holds.** It is above zero on all five days with every seed, in both rounds.
- **Predictions got slightly better overall,** by 0.5 to 4% for each model and seed. That may come from the extra 1,500 steps and not from the people scenes. We did not test which.

### The Stage 1 gate: not passed

| The gate asks for | Result |
| --- | --- |
| Seeing the robot's plan lowers the score | No. +1.0% at first, 0.0% after pretraining |
| The 95% range stays above zero | No. It does with some seeds and not with others |
| The gain is close to zero for people who never see the robot | No use on its own. Where the plan does help, these people gain about as much |

**Where H1 stands:** not supported so far. Knowing the robot's plan does not reliably improve predictions of real people, and the small gains that appear fail the placebo checks.

**Where H2 stands:** half answered. Seeing the head clearly improves forecasting, by about 6%, but there is no sign that it matters more for reactions, because no reaction has been detected.

**Strongest reason to doubt both:** we may be averaging away the effect. Someone passes within 1 m of the robot in only 394 of the 12,257 graded scenes, and we never graded close encounters on their own. The head result also comes from one room and one dataset.

### Close encounters on their own

**The rule, written before training.** A close encounter is a scene where the robot's plan would come within 1.5 m of the person if they kept walking as they were. The main test is Scenario 3, because most people in Scenario 4 were told to follow the robot. It counts as a predicted reaction only if all three hold, with every one of three seeds:

1. In close encounters, the robot's plan helps the path-only model, with a 95% range above zero.
2. The plan helps more in close encounters than in the other Scenario 3 scenes.
3. If the robot stops, the path-only model's prediction moves at least twice as far in close encounters as in the others.

This is checked with and without pretraining. If only one of the two passes, that is a hint and not a result, because there were two chances to be lucky.

**A limit we already know.** The placebo with people who never see the robot cannot be used here: only 5 of the 774 scenes qualify. So even a pass could not rule out that the plan gives away how the driver steered around people (H3).

**The result: not met.** Each cell shows seeds 0, 1 and 2, for Scenario 3 and the path-only model. There are 774 close encounters and 7,372 other scenes, both from 15 recordings.

| Part of the rule | Without pretraining | With pretraining |
|---|---|---|
| 1. Plan gain in close encounters | +2.6%, −0.1%, +0.7% | −2.5%, +1.7%, +0.1% |
| 1. Seeds with a 95% range above zero | 0 of 3 | 0 of 3 (seed 1 sits on the line: −0.0 to +3.3%) |
| 2. Plan gain in the other scenes | +1.8%, +0.8%, +1.3% | +0.5%, +3.0%, −0.7% |
| 2. Seeds where close encounters gain more | 1 of 3 | 1 of 3 |
| 3. How much further predictions move if the robot stops (needed: 2 times) | 0.97, 1.07, 1.01 times | 0.90, 0.89, 0.91 times |

The third part is the plainest. When the robot stops instead of carrying on, the predicted path moves about 2 cm, and it moves no further for someone in the robot's way than for anyone else.

**The head still helps in close encounters.** With the plan known, it improves predictions by 6.8%, 6.2% and 8.6%, or 7.3%, 7.3% and 7.7% with pretraining. In the other Scenario 3 scenes it gives about the same, 6 to 8%. So this is the ordinary forecasting gain, and not a sign that the head matters more for reactions (H2).

**Scenario 4, reported beside the main test.** Without pretraining, the plan seemed to help in close encounters for two seeds (+3.5% and +3.2%) but not the third (+0.2%). With pretraining, the three seeds gave −2.5%, +2.4% and −2.4%. That is not a steady effect.

**How big a reaction could this have missed?** Worked out after seeing the results, so it is a description and not a test. Averaging the three seeds, the plan's gain in close encounters is +1.1% (95% range −0.6 to +2.9%) without pretraining, and −0.2% (−1.5 to +0.9%) with it. Those ranges leave out the luck of training. A gain of a few percent could still be there, so this does not show that people ignore the robot. It shows that these models, on this data, do not find a reaction.

**What we still cannot tell apart:** people hardly reacting in this room, and reactions that happen but that this setup is unable to learn from so few close scenes. One way to separate them is to plant a reaction of known size in the real recordings and see whether the same comparison finds it.

### Would we have noticed a reaction? Planting one

**Why.** Finding nothing can mean that nobody reacted, or that the test is too weak to notice. To tell these apart, we add a made-up reaction of known size to a copy of the real recordings and run the same comparison. This is a check of our test. It is never evidence about people.

**What is planted** (`src/whatif/planted.py`). Whenever the robot is on course to pass within 1.5 m in the next 2 seconds, the person steps aside, away from the side it will pass on, and drifts back afterwards. They use only what the robot has done so far. Two sizes: 0.6 m, a full step, and 0.3 m. Everyone reacts every time, which is the easiest case to find.

**What we know before training,** from the planted recordings alone, in Scenario 3:

| | 0.3 m | 0.6 m |
|---|---|---|
| Close encounters that are left (774 without planting) | 432 | 290 |
| True path change if the robot stops, close encounters | 6.3 cm | 15.6 cm |
| True path change if the robot stops, other scenes | 1.2 cm | 2.6 cm |
| Planted movement in close encounters | 11.1 cm | 21.9 cm |
| The part of it missed by assuming the robot keeps going as it was | 1.8 cm | 4.4 cm |

- **Close encounters get fewer** because some people have already begun to step aside in the second we watch. If they kept walking like that, they would miss the robot. The same would happen with real reactions, so the rule above partly leaves out people who react early.
- **The plan adds little even when the reaction is real,** because the robot mostly does what its last second suggests. So parts 1 and 2 of the rule may be weak detectors. Part 3 should be the strong one: the true change is 5 to 6 times larger in close encounters.

**The rule, written before training.** Same script, same three-part rule, no pretraining, three seeds. A size counts as found if all three parts hold with every seed. What each outcome would mean:

- **All three parts hold:** the test would have caught a reaction of that size, if everyone reacted.
- **Only part 3 holds:** the test can see a reaction when we ask what happens if the robot stops, but not from the plan's gain. Then part 3 is the part of the real result to trust, and the gain on its own says little about H1.
- **Part 3 fails at 0.6 m:** the test is too weak, and the real result says nothing about H1 either way.

**The result: part 3 fails at 0.6 m, so the test is too weak.** By the rule above, the real result says nothing about H1 either way. Each cell shows seeds 0, 1 and 2, for Scenario 3 and the path-only model.

| Part of the rule | Planted 0.3 m | Planted 0.6 m |
|---|---|---|
| 1. Plan gain in close encounters | −2.4%, −1.3%, +4.1% | +0.1%, −2.5%, +4.1% |
| 1. Seeds with a 95% range above zero | 1 of 3 | 1 of 3 |
| 2. Plan gain in the other scenes | −1.7%, 0.0%, +0.7% | −0.2%, −0.6%, +3.0% |
| 2. Seeds where close encounters gain more | 1 of 3 | 2 of 3 |
| 3. How much further predictions move if the robot stops (needed: 2 times) | 1.04, 1.17, 1.35 times | 1.17, 1.13, 1.18 times |
| The same for the planted truth | 5.1 times | 6.1 times |
| Reaction score in close encounters (1 = perfect) | −0.09, −0.14, −0.26 | −0.02, 0.00, −0.02 |

At 0.6 m, everyone in the robot's way takes a full step aside. When the robot stops instead, the true path changes by 15.6 cm. The model's prediction changes by 3 to 4 cm, about as much as for people who are not in the way, and the reaction score of zero says that even this small change is not the right one. Seeing the head does not help: 0.78 to 0.85 times at 0.6 m.

**Is the check itself broken?** We looked, and found no sign of it. A separate calculation from the saved scores gives the same numbers. A perfect predictor gets a reaction score of 1.0 and passes part 3. The history is identical in both versions of each scene, so the question we ask the model is fair.

**What this changes.** The sections above say that the models found no reaction in the real recordings. That is still true, but it can no longer be read as a hint that people hardly reacted. The same models would also have found nothing if everybody had stepped 0.6 m aside. The forecasting gain from the head does not depend on this check.

**A possible reason** (tested below, and not the main one)**.** The robot nearly always does what its last second suggests, so a model can predict the reaction from that second and never learn to look at the plan. Of all 20,213 scenes, 4,292 contain more than 5 cm of planted movement at 0.6 m, but in only 1,098 of them does the plan change the reaction by more than 5 cm compared with assuming that the robot keeps going. For 10 cm, it is 577. (Counted after seeing the result.) The other possible reason is that the model or its training is not good enough on this amount of data.

**How to tell these two apart:** keep the planted reaction, but give the training scenes varied robot plans, such as stopping or turning, and work out the planted reaction to each. If the model then finds the reaction, the recordings are the problem and not the model.

### Planting it again, with varied robot plans

**Why.** The planted reaction was missed either because the recorded robot is too predictable, or because the model cannot learn a reaction from this much data. Here we change only the first. This too is a check of our test, and never evidence about people.

**What changes** (`vary_plans` in `src/whatif/planted.py`). In the training scenes, the robot's next 3 seconds are picked at random: a quarter carry on as recorded, a quarter stop dead, and half turn 30 to 90 degrees left or right. The 0.6 m reaction is worked out for the new plan. The second we watch, the number of scenes, the models and the training all stay the same. The test scenes are exactly those of the last check, with the robot's real plans.

**What we know before training.** The plan changes the reaction, compared with assuming the robot keeps going, in this many of the 20,213 scenes:

| By more than | Recorded plans | Varied plans (seeds 0, 1, 2) |
|---|---|---|
| 5 cm | 1,098 | 2,261, 2,349, 2,298 |
| 10 cm | 577 | 1,597, 1,650, 1,610 |
| 20 cm | 232 | 899, 934, 893 |

**The rule, written before training.** Scenario 3, path-only model, 0.6 m, no pretraining, three seeds. The reaction counts as found if both of these hold with every seed:

1. If the robot stops, the prediction moves at least twice as far in close encounters as in the other scenes. This is part 3 of the old rule.
2. The reaction score in close encounters is at least 0.2. The path-only model reached about 0.25 in the toy world. Without this, a model could pass part 1 by moving people the wrong way.

The plan's gain is reported but does not count. In the test scenes the robot mostly keeps going, so the gain would be small even for a perfect model.

What each outcome would mean:

- **Found:** the model can learn a reaction from this many scenes, if the robot's plans vary. Then the recorded plans are the problem, and H1 needs data where the plan really varies.
- **Not found, but better than before with every seed** (both numbers above every seed of the last check: 1.18 times and 0.00): varied plans help but are not enough. More close encounters or a better model are needed as well.
- **Not found, and no better:** varied plans are not the main thing missing. The model, its training, or the number of close encounters has to change first. This check cannot tell those three apart.

**Two limits.** Stopping dead is one of the training plans and also the question we grade, so a pass shows that this question can be learned, not that the model copes with plans it never saw. And everyone reacts every time, which real people do not.

**The result: not found, and no better.** Each cell shows seeds 0, 1 and 2, for Scenario 3 and the path-only model, on the same 290 close encounters and 7,856 other scenes as before.

| | Recorded plans (last check) | Varied plans | Needed |
|---|---|---|---|
| 1. How much further predictions move if the robot stops | 1.17, 1.13, 1.18 times | 1.24, 1.42, 1.23 times | 2 times |
| 2. Reaction score in close encounters | −0.02, 0.00, −0.02 | −0.02, 0.00, 0.00 | 0.2 |
| Plan gain in close encounters (does not count) | +0.1%, −2.5%, +4.1% | −1.8%, +3.0%, +1.7% | |

The first number rose a little with every seed, but the reaction score stayed at zero, so the extra movement is not the right movement. "Better" needed both numbers to beat the last check with every seed, and seed 0's score did not. Seeing the head does not help here either: 0.89, 0.92 and 0.97 times, with scores of 0.00, 0.01 and −0.01. The first row was recomputed separately from the saved scores and matches. The reaction score cannot be, because the files keep how far each prediction moved and not in which direction.

**What this means.** *Corrected on 25 December: the 0.2 bar for the reaction score was out of reach with real walking (see "How well could anyone do?" below). The result "not found" stands, because part 1 was reachable and also failed.* Predictable robot plans are not the main reason that the planted reaction is missed. By the rule, the model, its training, or the number of close encounters has to change first, and this check cannot say which. H1 on real people stays open.

**A clue, worked out afterwards and not a test.** The model gets little practice at reactions. Swapping one random robot plan for another changes the path by more than 5 cm in 33% of toy scenes, but in only 11% of these planted ones. Training is also shorter: 1,500 steps against 2,000 in the short toy run, which scored 0.21 with the path-only model, and 6,000 in the long one. Together, that is about 4 times less practice than the short toy run and 12 times less than the long one.

**A next check that would use this clue:** the same planted scenes and varied plans, with close encounters drawn more often in training and more steps, so that the model gets as much practice as in the toy world. Only the path-only model that knows the plan is needed. If even that misses a reaction that everyone shows, the model itself is the problem.

### Planting it a third time, with as much practice as in the toy world

**Why.** This tests the clue above: maybe the model could learn the reaction, but meets it too rarely. This too is a check of our test, and never evidence about people.

**What changes.** Only how the model practises. The planted 0.6 m reaction, the model and the test scenes are those of the last check.

- **More close encounters.** Three quarters of every training batch are drawn from close encounters, picked by the first second and the robot's plan, never by what the person did next. The rest are drawn from all scenes.
- **More steps:** 6,500 instead of 1,500.
- **Ten sets of varied plans instead of one,** switched every 150 steps, so the same person meets different robots. The toy world also brings new scenes every 150 steps.

Only the path-only model that knows the plan is trained.

**What we know before training.** Swapping one random plan for another changes the path by more than 5 cm in 30% of the scenes the model now practises on, against 11% before and 34% in the toy world. Counted over the whole training, that is about 3 times the practice of the short toy run (reaction score 0.21) and as much as the long one (0.22 to 0.27). One thing stays poorer than in the toy world: the close encounters come from about 1,700 different scenes per training set, and only 900 when the largest day is left out, so each is seen hundreds of times.

**The rule, written before training,** is the same as last time. Scenario 3, three seeds, and both must hold with every seed:

1. If the robot stops, the prediction moves at least twice as far in close encounters as in the other scenes.
2. The reaction score in close encounters is at least 0.2.

New this time, and not part of the rule: the reaction score in close encounters from the *training* days, to help explain a miss.

What each outcome would mean:

- **Found:** practice was what was missing.
- **Not found, but the training days score at least 0.2 with every seed:** the model learns the reaction for people it has seen, but it does not carry over to new days. Then more, and more varied, close encounters are needed.
- **Not found, and the training days score below 0.2 with every seed:** the model does not learn the reaction even with plenty of practice, so the model itself has to change.
- **Anything in between:** not found, and the cause stays open.

**Two limits.** More steps, more close encounters and more plans change together, so a pass would not say which of them helped. And the varied plans cannot be used on the real recordings, because nobody knows how those people would have reacted to a robot that turned or stopped. So even if this passes, the same practice has to find the planted reaction with the *recorded* plans before we use it to grade real people again.

**The result: not found, and the training days score below 0.2 too.** Each cell shows seeds 0, 1 and 2, for Scenario 3 and the path-only model, on the same 290 close encounters and 7,856 other scenes as before.

| | Varied plans (last check) | With much more practice | Needed |
|---|---|---|---|
| 1. How much further predictions move if the robot stops | 1.24, 1.42, 1.23 times | 1.44, 1.53, 1.30 times | 2 times |
| 2. Reaction score in close encounters | −0.02, 0.00, 0.00 | −0.09, −0.09, −0.09 | 0.2 |
| Reaction score in close encounters of the training days (does not count) | not measured | −0.13, −0.15, −0.14 | |

If the robot stops, predictions in close encounters now move 9 to 10 cm, nearer to the true 15.6 cm. But the direction is only loosely right: on a scale where 1 is exactly the right direction and 0 is unrelated, they score 0.16 to 0.22. People who are not in the way are moved 7 cm, where the truth is 2.6 cm. Both parts of the rule were recomputed separately from the saved scenes and match. The training-day score was not.

**What this means.** *Corrected on 25 December: the 0.2 bar for the reaction score was out of reach with real walking (see "How well could anyone do?" below). The result "not found" stands, because part 1 was reachable and also failed.* *But the conclusion that the model itself has to change does not stand: it rested on that bar.* By the rule, the model does not learn this reaction even with plenty of practice, so the model itself has to change. It misses the reaction even on the days it trained on, so more recordings of the same kind would probably not fix it. H1 on real people stays open.

**What we do not know.** The same model does learn reactions in the toy world, so something about these scenes is harder. Two candidates: real walking varies so much that a reaction of a few centimetres is lost in it, or the planted rule itself is too hard for the model to work out.

**A next check that would tell them apart:** the same training, but on people who walk perfectly straight apart from the planted reaction. If the model then finds it, real movement hides the reaction, and training has to bring it out. If not, the model cannot work out the rule, and how it takes in the robot's plan has to change.

### Planting it a fourth time, with people who walk perfectly straight

**Why.** Real walking may hide the planted reaction, or the model may be unable to work out the planted rule at all. This check takes the real walking away. It too is a check of our setup, and never evidence about people.

**What changes** (`walk_straight` in `src/whatif/planted.py`). Everyone starts from where they really were at the last frame we watch, and walks in a straight line at their average speed over the first second, before and after that moment. The planted 0.6 m reaction is then worked out for that straight path. It is the only thing left to predict. The robot, the varied plans, the model and the training are those of the last check.

**What we know before training,** in Scenario 3:

| | Real walking | Straight walking |
|---|---|---|
| Close encounters | 290 | 232 |
| True path change if the robot stops, close encounters | 15.6 cm | 14.6 cm |
| The same, other scenes | 2.6 cm | 1.8 cm |
| How far people end up from "keeps walking as they were", on average, close encounters | 65 cm | 44 cm |
| The same, other scenes | 49 cm | 6 cm |

The close encounters are not the same scenes as before, because the paths are different. The robot's plan matters in 25% of the scenes the model practises on, against 30% in the last check, so it gets slightly less practice.

**The rule, written before training,** is the same as last time. Scenario 3, path-only model, three seeds, and both must hold with every seed:

1. If the robot stops, the prediction moves at least twice as far in close encounters as in the other scenes.
2. The reaction score in close encounters is at least 0.2.

What each outcome would mean:

- **Found:** the model can work out the rule, and real movement is what hides it. Training then has to bring the reaction out.
- **Not found with any seed:** the model cannot work out the rule even when nothing else happens. How it takes in the robot's plan has to change first.
- **Found with one or two seeds only:** not found, and the cause stays open.

**One limit.** With nothing else to predict, 0.2 is a low bar. It shows that the model has started to learn the rule, not that it has learned it well, so the score itself matters as much as the pass.

**The result: found, with every seed.** Each cell shows seeds 0, 1 and 2, for Scenario 3 and the path-only model.

| | Real walking (last check) | Straight walking | Needed |
|---|---|---|---|
| 1. How much further predictions move if the robot stops | 1.44, 1.53, 1.30 times | 6.63, 6.25, 6.42 times | 2 times |
| The same for the planted truth | 6.1 times | 8.3 times | |
| 2. Reaction score in close encounters | −0.09, −0.09, −0.09 | 0.71, 0.69, 0.71 | 0.2 |
| Reaction score in close encounters of the training days (does not count) | −0.13, −0.15, −0.14 | 0.81, 0.78, 0.82 | |

Both parts of the rule were recomputed separately from the saved scenes and match.

**What this means.** The model can work out when and which way people step aside, on days it never saw. By the rule, real movement is what hides the reaction. The model, the way it takes in the robot's plan and the amount of training are all good enough for the planted rule itself.

### How well could anyone do? The bar was too high

**Why.** Found after seeing the last result. With real walking, whether someone ends up in the robot's way depends on where they walk next, and nobody can know that from the first second. So even a perfect model cannot score 1.

**The calculation** (`scripts/planted_ceiling.py`, no training). This predictor knows the planted rule exactly. It guesses how each person walks on by trying 200 continuations, taken from people at a similar speed on other recording days, and averages the reaction over them. Scenario 3, 0.6 m:

| | Knows the rule | Model, much more practice | What we asked for |
|---|---|---|---|
| Reaction score in close encounters | 0.11 (95% range 0.04 to 0.19) | −0.09, −0.09, −0.09 | 0.2 |
| How much further predictions move if the robot stops | 5.3 times | 1.44, 1.53, 1.30 times | 2 times |

At 0.3 m it is much the same: 0.12 and 5.8 times. This is an estimate and not a strict limit: seeing the head, or a better guess of how people walk on, could raise it.

**What has to be corrected.**

- **The 0.2 bar was a mistake.** It came from the toy world, where people walk much more predictably. No model could be expected to pass it with real walking, so it should not be used there again.
- **"Not found" still stands** in all the checks with real walking. The other part of the rule, 2 times, was reachable, and the model failed that too. It also scores about 0.2 below what is possible.
- **"The model itself has to change" does not stand.** It rested on the training days scoring below 0.2, which was probably out of reach as well (not calculated for those days). The straight-walking check points to real movement instead.

**What this means for H1.** Even if everyone took a full step aside every time, only about a tenth of the change could be predicted from the first second. So on real people, any reaction score will be small at best, and a test for H1 has to be judged against what is reachable.

**A next check:** ask a simpler question that needs no large model. In close encounters, do people end up further to the side away from the robot than people who walk alike but are not in its way? Try it on the planted 0.6 m and 0.3 m reactions first. Only if it finds those, by a rule fixed in advance, use it on the real recordings. It would show whether people move aside at all. It would not yet show that a model can predict it, and since the driver could see everyone (H3), it needs a placebo as well.

### A simpler test: do people move aside at all?

**Why.** Real walking hides the planted reaction from the large model. A simple count over many people may still see it. This section only checks the test on planted reactions. It is never evidence about people.

**The test** (`src/whatif/sideways.py`). Nothing is trained.

1. Watch the first five frames, 0.4 seconds. Pick everyone the robot is heading for: if both go on as they are, it passes within 1.5 m in the next 5 seconds, but not yet within 2.
2. Look where they are 1 to 2.5 seconds later. Compare that with 20 people from other recordings who walked at the same speed, in the same direction and place, with no robot within 2.5 m of their way.
3. Count how many ended up further to the side away from the robot than those 20 did on average. If nobody reacts, that should be about half.
4. To see what luck looks like, give every recording the robot of another recording and count again, many times. Nobody can have reacted to that robot.

**What we plant.** Every robot in this check comes from another recording, and people are given a made-up reaction to it. So the planted reaction is the only one there. The script never looks at how people moved around their own robot, which keeps the real question untouched.

**How it was designed.** We tried several versions on such shuffled recordings and kept the one that saw the 0.3 m step best. The first version pointed the wrong way: many people had already begun to step aside in the second we watched, so they seemed to turn back. That is why the test now starts from the first 0.4 seconds. The tuning used Scenario 3, so the rule below uses new shuffles. Scenario 4 was not used for tuning and is reported as an extra check.

**The rule, written before the final run.** Scenario 3, 200 new shuffles per case. A reaction counts as found in a shuffle if the count is higher than in 95% of 400 other shuffles with nothing planted. The test is good enough to use on real people if all of these hold:

1. The 0.6 m step is found in at least 80% of the shuffles.
2. The 0.3 m step is found in at least 80% of the shuffles.
3. With nothing planted, "found" comes up in at most 10% of them. By design it should be about 5%.

Reported, but not part of the rule: 0.6 m when only half the people react, and all of it again in Scenario 4.

What each outcome would mean:

- **All three hold:** we can ask the real recordings, with their own rule and placebo fixed first.
- **Only 1 and 3 hold:** the test can show a full step aside but not a small one. A miss on real people would then only rule out large reactions.
- **1 or 3 fails:** this test is no use here either.

**The result: all three parts hold.** Each cell shows the average share of people who end up further away, and how often that counts as found.

| Planted reaction | Scenario 3 (the rule) | Needed | Scenario 4 (extra check) |
|---|---|---|---|
| 0.6 m, everyone | 63.8%, found in 100% | 80% | 64.5%, found in 100% |
| 0.3 m, everyone | 55.4%, found in 96% | 80% | 56.0%, found in 68% |
| Nothing | 47.9%, "found" in 3% | at most 10% | 49.6%, "found" in 2% |
| 0.6 m, half the people (does not count) | 55.9%, found in 98% | | 56.7%, found in 74% |

- **How many people:** about 690 in Scenario 3 and 370 in Scenario 4. The same person is counted again every half second, so these are not separate encounters. The shuffles take that into account, because they keep each robot's path in one piece.
- **Luck in Scenario 3 is centred on 48% and not 50%.** So a real count has to be compared with the shuffles, never with half.
- **Rechecked:** a separate calculation, one person at a time, gives the same share in all six shuffles we compared.

**What this means.** The simple test sees reactions that the large model missed. It could show a small step of 0.3 m if everyone took it, or a full step if half the people did. In Scenario 4 it is weaker and would miss the smaller reactions in about a third of cases.

**Limits.**

- The design was tuned on Scenario 3 with other shuffles of the same people. Scenario 4 was not used for tuning, and the test works there too, but less well.
- The planted step always goes away from the robot, and starts within 2 seconds of the closest point. People who slow down, stop, or react much earlier would be missed.
- The shuffles assume that a robot from another recording is a fair stand-in. The real driver could see everyone and may have steered around them, which could move the count without any reaction. So the real test needs a placebo as well.

**Before using it on real people:** fix the rule and the placebo first. There are 610 such moments with people's own robot in Scenario 3 and 205 in Scenario 4. We counted them without looking at how those people moved.

### Do people move aside for the real robot?

**This is the first time the simple test looks at people and their own robot.** Everything in this part was written before that count was made. `scripts/sideways_real.py` only makes it when given `--look`.

**The planned placebo turned out to be empty.** We wanted to repeat the count for people who could not see the robot. There are none in Scenario 3 and one in Scenario 4: the test only counts people the robot will meet within 5 seconds, and all of them have it in view. Two other checks replace it.

1. **The same robot at another time.** Each recording keeps its own robot, but from at least 15 seconds earlier or later, and only people whose real robot was out of the way are counted. Nobody can have reacted to that robot. It has the same room, day, driver and habits, so it is a stricter picture of luck than a robot from another recording. The real count has to beat both.
2. **Only robots that were not being steered.** The driver could see everyone, and may have steered to the side a person was not going to. So we count again using only moments when the robot had stood still or kept straight on at a steady speed for the last 3 seconds (never more than 0.1 m off).

**How many, and what we could notice.** Worked out with robots from other recordings, before looking.

| | Moments with the real robot | 0.3 m step found | 0.6 m step found |
|---|---|---|---|
| Scenario 3, everyone | 610, from 16 recordings | 82% | 100% |
| Scenario 3, robot not being steered | 386, from 16 recordings | 68% | 100% |
| Scenario 4, everyone | 205, from 8 recordings | 8% | 92% |
| Scenario 4, robot not being steered | 161, from 8 recordings | 8% | 84% |

The 3 seconds and 0.1 m were chosen by the number of moments alone. A first version with parked robots only had 63 moments, which was too few.

**The rule.** Scenario 3, 400 new shuffles of each kind. "Found" means the real count is higher than in 95% of the shuffles of both kinds.

- **Found for everyone, and also when the robot was not being steered:** people move aside for this robot. The next question is how much of that a model can predict, judged against what is reachable.
- **Found for everyone only:** people end up further away, but we cannot tell their reaction from the driver's steering.
- **Not found for everyone:** no sign that people move aside, whatever the second check says. A step of 0.6 m by everyone would then be ruled out, and one of 0.3 m would be unlikely. Smaller or rarer reactions, slowing down and stopping stay possible.
- **Lower than in 95% of the shuffles of both kinds:** people end up nearer the robot. Reported as such, and not as a reaction we were looking for.

Scenario 4 is reported beside it and does not count. Most people there were told to follow the robot, and the test is too weak there for a small step.

**The result: found, in both checks.** The first line of the rule applies. Shares of people who end up further to the side away from the robot:

| | Real robot | Luck, robot from another recording | Luck, same robot at another time | Luck does as well in |
|---|---|---|---|---|
| Scenario 3, everyone (the rule) | **61.6%** of 610 | 47.5%, bar 51.0% | 48.0%, bar 54.0% | 0 of 400 and 0 of 400 |
| Scenario 3, robot not being steered (the rule) | **59.8%** of 386 | 47.5%, bar 52.2% | 47.5%, bar 55.7% | 0 of 400 and 0 of 400 |
| Scenario 4, everyone (does not count) | 63.4% of 205 | 50.1%, bar 55.6% | 52.1%, bar 60.4% | 0% and 1.8% |
| Scenario 4, robot not being steered (does not count) | 61.5% of 161 | 49.8%, bar 56.0% | 52.1%, bar 61.8% | 0% and 5.2% |

- **How big:** a planted step gives 55.2% at 0.3 m and 64.1% at 0.6 m in Scenario 3, so the real count lies between those two. That compares shares only. It does not say that each person moves that far: some may move a lot and many not at all.
- **Rechecked:** separate code, one person at a time, gives exactly the same 61.6% and 63.4%.
- **The test was a little weaker than the table above says.** With the final 400 shuffles the bars came out higher, and 0.3 m would have been found in 71% of tries for everyone (82% before) and in 50% when the robot was not being steered (68% before). That matters for a miss, not for a find.

**Looked at afterwards, so not part of the rule.**

- No single recording carries it. Leaving one out of Scenario 3 gives 60.4% to 63.0%, and drawing the recordings again gives a 95% range of 56% to 67%. It is above half in 13 of the 16 recordings.
- The day 18 May is weaker, 52% of 109 moments, against 62% to 68% on the other three.
- Neighbouring moments overlap. With one vote per unbroken stretch it is 67.6% of 324.
- It is much the same for a robot that is moving (60.9%) and one that is slow or standing (63.2%).

**What this means.** In these recordings people make room for the robot, and chance or the driver's steering in the last 3 seconds do not explain it. This is the first sign in this project of a reaction by real people. It does not pass the Stage 1 gate, which asks whether the robot's *plan* improves predictions.

**Limits.**

- **It may be the robot being there, and not its plan.** The count is as high for a slow or standing robot. H1 needs people to react to what the robot does next.
- **Some may have chosen their way earlier.** Someone who had already decided to walk past the robot can look, for 0.4 seconds, as if they were heading closer to it. That is still making room, but it started before the moment we watch.
- **The driver could still matter.** They may have picked a clear course more than 3 seconds before. This check cannot see that.
- **It is one robot, one room and a few people per day**, and the test was tuned on shuffled versions of the same Scenario 3 people.

### Do people respond to the robot changing course, or only to it being there?

**Everything down to "The result" was written before looking at how people moved around their own robot.** The code is `src/whatif/course.py` and `scripts/course_test.py`.

**The test.** Nothing is trained.

1. Compare the robot's course at 0.4 seconds with its course at 1.4 seconds. Keep moments when it shifted at least 0.2 m to one side of a walking person, and when the old or the new course would pass within 2 m of them, more than a second later.
2. Look where the person is 1 to 2.5 seconds after that, next to 20 people from other recordings who walked alike with no robot in their way. Did they end up further to the side the robot did **not** turn to?
3. Count this apart for robots that turned further out to their own side and robots that turned across to the other, and average the two shares. Someone who only avoids where the robot was going to pass adds to one share and takes the same from the other, so that cancels out.

**The driver check.** The driver could see everyone, so the robot may turn because of the person. We repeat the count with a turn the robot makes 3.5 seconds later, when the person's movement is nearly over. If that is also above luck, the driver steers away from where people go, and a find in the main count could be that too.

**How many, and what we could notice**, from robots of other recordings:

| Planted reaction | Scenario 3 (167 + 229 moments, 15 recordings) | Scenario 4 (87 + 73 moments, 8 recordings) |
|---|---|---|
| 0.1 m away from the turn | found in 88% | 36% |
| 0.2 m away from the turn | 100% | 96% |
| 0.3 m away from the turn | 100% | 100% |
| 0.6 m away from the old course, ignoring the turn (should not be found) | 0% | 0% |

The distances were chosen by the number of moments alone.

**The rule.** Scenario 3, 400 new shuffles of each kind, the same two kinds of luck as before. "Found" means higher than in 95% of the shuffles of both kinds.

- **Main count found, driver check not found:** people respond to where the robot turns, and not only to it being there. That is what H1 needs. The next question is how much of it a model can predict.
- **Both found:** we cannot tell people's response from the driver's.
- **Main count not found:** no sign of a response to the turn. If everyone moved 0.2 m or more within 2.5 seconds we would have seen it. Slower, smaller or rarer responses stay possible, and so do slowing down and stopping.
- **Main count lower than in 95% of the shuffles of both kinds:** people end up on the side the robot turned to. Reported as such.

Scenario 4 is reported beside it and does not count, because most people there were told to follow the robot.

**Known limits, before looking.** Someone who already responded during the turn itself is compared with people who walk as they do by then, so an early response is partly hidden. A driver who guesses a person's next move in advance would not show up in the driver check.

**The result: not found.** The third line of the rule applies.

| Away from the side the robot turned to | Real robot | Luck, robot from another recording | Luck, same robot at another time | Luck does as well in |
|---|---|---|---|---|
| Scenario 3 (the rule) | **51.4%** of 396 | 50.4%, bar 54.6% | 50.6%, bar 56.4% | 32% and 43% |
| Scenario 3, driver check | 53.4% of 357 | 50.3%, bar 54.2% | 51.1%, bar 57.5% | 10% and 29% |
| Scenario 4 (does not count) | 53.7% of 160 | 50.5%, bar 56.4% | 48.9%, bar 59.8% | 20% and 23% |
| Scenario 4, driver check (does not count) | 45.4% of 152 | 50.5%, bar 56.5% | 49.5%, bar 61.7% | 93% and 73% |

- **It is not that the test was too weak.** In the same final run it found a planted 0.1 m step away from the turn in 94% of tries, and 0.2 m in all of them.
- **Rechecked:** separate code, one person at a time, gives the same 51.4% and 53.7%.

**Looked at afterwards, so not part of the rule.**

- **How small a response could still hide.** Drawing the recordings again gives a 95% range of 46.6% to 55.6% in Scenario 3. A planted 0.1 m step by everyone gives about 60%. So a typical response is probably smaller than 0.1 m, or something like 0.3 m by at most a fifth of people.
- **The same people do avoid the robot's old course.** Counted against the side the robot was going to pass on before it turned, 60.3% end up further away in Scenario 3 (95% range 53% to 66%) and 72.2% in Scenario 4 (66% to 80%). That fits the 61.6% of the earlier count.
- Moments when the robot would pass within 1 m give 58.7% away from the turn, and those at 1 to 2 m give 45.7%. This is one of several splits tried after seeing the result, so it is a hint to test on other data and not a finding.

**What this means.** In these recordings people make room for where the robot is or was heading, and show no sideways response to it changing course. H1 needs the second. This also fits the Stage 1 result that knowing the plan does not reliably improve predictions: there seems to be little or nothing of this kind to learn here. It does not show that people never respond to a robot's plan.

**Limits.**

- Only sideways movement within 2.5 seconds is counted. Slowing down, stopping and later responses are not.
- The robot is slow, typically about 0.2 m/s in the moments counted earlier. A slow robot that turns gives people little reason to respond.
- A response that began while the robot was still turning is partly hidden.

## Stage 2: the robot plans

### Could knowing how people react help at all?

No trained model is used here. In Stage 1 we set a bar before asking what was reachable, and it turned out to be out of reach. So this comes first: three planners drive the same 300 streets, each with 7 people. Two of them look inside the simulator, which no real robot can.

| Planner | Streets with a collision | Time to the goal |
|---|---|---|
| Assumes everyone keeps walking | 8.0% | 9.02 s |
| Knows where everyone is going, but not that the robot changes it | 0.7% | 9.08 s |
| Knows everything, reactions included | 0.3% | 8.17 s |

Against "keeps walking", knowing everything gives 7.7 points fewer collisions (95% range 4.7 to 10.7) and saves 0.84 s (0.75 to 0.93). Knowing only the way gives 7.3 points fewer (4.3 to 10.7) and saves no time (0.07 s slower, 0.04 faster to 0.18 slower). A collision cost of 3, 10 or 30 metres of progress gives nearly the same numbers.

**What this means.** There is room to pass the gate. But the two kinds of knowledge do different jobs: knowing where people are going prevents the collisions, and knowing how they react saves the time. So the model with the plan has to be compared with the one without it, and time matters as much as collisions.

**Limits.**

- These are ceilings from perfect knowledge. Our model learns in another world, sees one person at a time, and has never seen people with goals or people avoiding each other. It will do worse, perhaps no better than "keeps walking".
- The number of people was chosen here. With 3 people "keeps walking" had a collision on only 0.6% of streets, which leaves nothing to improve.
- The people are made up. This is about the planner and not about real people.

### The trained models, on trial streets

*27 December 2026. These are practice streets, not the gate.*

Six head models were trained on the toy world only, with the Stage 0 settings: three with the robot's plan and three without. In the toy world they match Stage 0: a reaction score of 0.38, 0.36 and 0.43 with the plan. Raw numbers are in `results/planner_models.json`.

**Their forecasts barely carry over.** In the second simulator, for 1,115 people within 4 m of the robot, the average error is 0.54 m with either kind of model and 0.57 m for "keeps walking". The reaction score of the models with the plan is -0.10, -0.12 and -0.12: worse than assuming nobody reacts. This was one kind of moment only: the robot driving straight, and then either going on or stopping.

**Corrected 27 December 2026.** Those three numbers are not the reaction score used in the toy world. `planner_compare.py --predict` compared average distances, while the toy world's score squares them, and the toy world swaps random plans instead of going on or stopping. So 0.39 and −0.11 should not have been set side by side, as the README and demo did. Scored the same way, with random plans on 240 practice streets (`scripts/reaction_exam.py`), the models get −0.11, −0.21 and −0.21, on average **−0.17** (95% range −0.23 to −0.12). When the robot only goes on or stops, they average −0.01 (−0.05 to +0.03). Someone who knows this world's rules would score about 0.57. The conclusion stands: the reactions do not carry over. The gate does not use this score.

**In the planner, on 120 streets with 7 people each:**

| Planner | Streets with a collision | Time to the goal |
|---|---|---|
| Keeps walking | 5.8% | 8.95 s |
| Our model without the plan | 1.7% (0.8, 1.7, 2.5) | 9.28 s |
| Our model with the plan | 2.2% (1.7, 2.5, 2.5) | 9.24 s |

Against "keeps walking", with 95% ranges over streets:

- Without the plan: 4.2 points fewer collisions (0.6 to 8.3), 0.34 s slower (0.21 to 0.46).
- With the plan: 3.6 points fewer (8.3 fewer to 0.6 more), 0.29 s slower (0.16 to 0.42).
- With against without the plan: no clear difference, in collisions (+0.6 points, -1.7 to +2.8) or in time (-0.05 s, -0.16 to +0.06).

**Is it just caution?** A slower robot that crashes less may only be keeping its distance. So "keeps walking" was told to leave more space on the same streets (`scripts/planner_margins.py`):

| Space it leaves | Streets with a collision | Time |
|---|---|---|
| 0.1 m, the setting used for every planner | 5.8% | 8.95 s |
| 0.2 m | 6.7% | 9.25 s |
| 0.3 m | 5.0% | 9.47 s |
| 0.4 m | 4.2% | 9.72 s |
| 0.5 m | 0.8% | 9.87 s |

For about the same time as the models (9.25 s), extra space did not lower collisions. So the models seem to add something beyond caution, but 120 streets have only a handful of collisions, and this needs the larger run.

**What to expect from the gate.** As written it asks for fewer collisions *without taking longer*. On these streets the models took about 0.3 s longer, so they will probably fail that half. The rule must not be loosened because of this.

### The gate: the rule, written before the run

*27 December 2026. Committed before any of these streets were driven.*

**The run.** 600 streets nobody has used (seeds from 1,000,000, in batches of 60), 7 people each, driven once by "keeps walking", three models with the plan and three without. Nothing about the models, the planner or the scoring changes from the trial above.

**The gate** is about the model with the plan, because that is the idea this project set out to test. It passes only if all of these hold:

1. Averaged over the three models, it has fewer collisions than "keeps walking", and the whole 95% range is below zero.
2. Each of the three models has fewer collisions than "keeps walking".
3. On average it takes no longer to arrive.

The 95% ranges come from redrawing whole streets. They do not cover the luck of training only three models of each kind.

**Reported beside it, whatever the gate says:**

- The same three lines for the model without the plan. This cannot pass the gate for the project.
- With the plan against without it. The plan helps if the 95% range for collisions or for time is wholly on the better side, and the other is not clearly worse.
- Is it more than caution? "Keeps walking" is told to leave 0.1, 0.15, 0.2, 0.3, 0.4 or 0.5 m of space on the same streets. Each kind of model is compared with the fastest of these that takes at least as long as it does. The model adds something beyond caution if it has fewer collisions than that, with the whole 95% range below zero.

**What I expect:** not passed. On the trial streets the models took about 0.3 s longer. The rule stays as it is.

Graded by `scripts/planner_gate.py`, which was checked on the trial streets first.

### The gate: the result

*27 December 2026. Run once, 600 streets. **Not passed.***

| Planner | Streets with a collision | Each model | Time | Collisions against "keeps walking" (95% range) | Time against it |
| --- | --- | --- | --- | --- | --- |
| Keeps walking | 6.7% | | 9.07 s | | |
| Model with the plan (the gate) | 4.8% | 5.5, 4.8, 4.0% | 9.33 s | −1.9 points (−4.0 to +0.1) | +0.26 s (+0.20 to +0.33) |
| Model without the plan | 2.8% | 3.3, 2.5, 2.5% | 9.34 s | −3.9 points (−5.9 to −2.1) | +0.27 s (+0.21 to +0.33) |

- **The gate fails twice.** The range for collisions just reaches past zero (line 1), and the robot takes longer (line 3). Line 2 holds: each of the three models had fewer collisions.
- **The model without the plan also fails,** on time only. Its drop in collisions is clear.
- **Giving the model the robot's plan made it worse:** 2.0 points more collisions than without it (95% range +0.7 to +3.3), with no difference in time (−0.01 s, −0.06 to +0.05). All three pairs of models go the same way. The trial on 120 streets was too small to show this. The range covers the choice of streets, not the luck of training only three models of each kind.
- **Why is not known.** On this simulator the model's reaction score is about −0.17, so it gets reactions wrong. A robot that counts on people moving in ways they don't would crash more. That fits, but it was not tested.
- **More than caution:** yes for the model without the plan. Leaving more space did not help "keeps walking": 6.7, 7.2, 6.0, 6.8, 6.8 and 6.8% at 0.1, 0.15, 0.2, 0.3, 0.4 and 0.5 m, while the time rose from 9.07 to 10.01 s. The rule picks 0.3 m (6.8%, 9.55 s), and the model has 4.1 points fewer collisions than that (−5.9 to −2.2).
- **For the model with the plan, that answer is fragile.** By the rule it is also yes, −2.1 points, but the range (−4.2 to −0.1) only just stays below zero. The 0.2 m version was 0.01 s too quick to be picked. Against that one the gap is −1.2 points (−3.2 to +0.7), which could be luck. The model without the plan still has clearly fewer: −3.2 (−5.2 to −1.4).
- **Rechecked:** separate code with plain counts and hand-written standard errors gives the same means and nearly the same ranges.

**In short:** knowing where people are heading helped the robot avoid them. The part this project was about, knowing how they react to its plan, did not help and probably hurt. All of this is in simulation.

## Chapter 2: does learning from many kinds of people help?

*28 December 2026. Run once, 600 streets (seed 2,000,000), 2,327 people within 4 m. The rule is in [plans/chapter-2-many-kinds.md](plans/chapter-2-many-kinds.md), committed before training. **Not passed.***

| Learned from | Score (95% range) | Each model | Size of guesses | Match in direction |
| --- | --- | --- | --- | --- |
| Chapter 1 model | −0.150 (−0.191 to −0.112) | −0.10, −0.18, −0.17 | 0.56 | 0.15 |
| 1 kind | −0.237 (−0.264 to −0.212) | −0.11, −0.08, −0.24, −0.34, −0.42 | 0.47 | −0.03 |
| 2 kinds | −0.174 (−0.199 to −0.149) | 0.01, −0.06, −0.40, −0.32, −0.10 | 0.41 | 0.01 |
| 3 kinds | −0.120 (−0.140 to −0.101) | −0.01, −0.12, −0.23, −0.20, −0.05 | 0.34 | 0.00 |
| 4 kinds | −0.106 (−0.126 to −0.088) | −0.12, −0.06, −0.14, −0.22, 0.00 | 0.30 | 0.01 |
| 5 kinds (the exam) | −0.055 (−0.069 to −0.042) | −0.04, −0.13, −0.05, −0.03, −0.03 | 0.23 | 0.00 |
| Knows the rules, not the person's kind | 0.53 | | 0.73 | 0.73 |

- **The pass rule fails on both lines.** The five-kinds average is below zero, not above it. One of the five models (−0.13) is worse than the best chapter 1 model (−0.10).
- **Variety does help:** five kinds score 0.182 higher than one (0.164 to 0.201). The rule's range covers the choice of streets. If the luck of which models were trained is added, it widens to 0.06 to 0.30, still above zero.
- **By the wording fixed in advance: variety made the model humbler, not wiser.** Learning from more kinds of people was not enough.
- **When the robot only goes on or stops** (beside the rule): −0.216 with one kind, −0.038 with five, and 0.027 for the chapter 1 models. With the luck of the models added, five against one could be chance there (−0.02 to 0.36).
- **No driving test.** The plan allowed it only after a pass. Seeds from 3,000,000 are unused.
- **Rechecked:** a separate script with its own replay, its own dice (32 rolls, full precision) and its own ranges differs by at most 0.014 for any model and gives the same answers.

### Size and direction

*Worked out after seeing the result, to test the word "humbler".*

Call the true change $t$ and the guessed change $g$. The score is

$$S = 1 - \frac{\lVert g - t\rVert^2}{\lVert t\rVert^2}$$

Let $b = \lVert g\rVert / \lVert t\rVert$ be the size of the guesses, and $c = \dfrac{g \cdot t}{\lVert g\rVert\,\lVert t\rVert}$ how well the directions match: 1 the same way, 0 unrelated, −1 opposite. Multiplying out the square, $\lVert g - t\rVert^2 = \lVert g\rVert^2 - 2\,g \cdot t + \lVert t\rVert^2$, gives

$$S = 2\,c\,b - b^2$$

If the direction is no better than chance ($c = 0$), all that is left is $-b^2$. The bigger the guess, the worse the score, and the best thing a model can do is guess nothing. For five kinds, $-0.23^2 = -0.05$, which is almost exactly the score it got.

From one kind to five, $b$ halves and $c$ stays at zero. So the whole gain comes from guessing less. The chapter 1 models have a better direction (0.15) but guess too big for it: with $c = 0.15$ the best size is $b = 0.15$, and theirs is 0.56.

### Who understands whom

Reaction scores in new scenes. Rows are what the model learned from, columns are who it met. The last row averages five models.

| | Turner | Slower | Hurrier | Same-sider | Curious |
| --- | --- | --- | --- | --- | --- |
| Turner | **0.42** | 0.19 | −0.93 | −0.06 | −0.41 |
| Slower | 0.10 | **0.48** | −1.37 | −0.12 | 0.10 |
| Hurrier | −0.46 | −1.13 | **0.42** | −0.26 | −0.67 |
| Same-sider | −0.06 | 0.06 | −0.46 | **0.42** | 0.27 |
| Curious | −0.15 | 0.17 | −0.91 | 0.19 | **0.61** |
| All five | 0.12 | 0.26 | −0.40 | 0.12 | 0.17 |

Each model is good with its own kind and often bad with the others. The models that met all five are never as good with a kind as the model raised on it, and still get hurriers wrong. One reason that fits, not tested: the kinds react in opposite ways, and nothing the model sees tells them apart before the robot moves.

All of this is in simulation, so it says nothing yet about real people.

## Chapter 3: does it help to have met someone before?

*28 December 2026. Run once, 600 streets (seed 4,000,000), 2,314 people within 4 m who had met the robot three times before. The rule is in [plans/chapter-3-getting-to-know-you.md](plans/chapter-3-getting-to-know-you.md), committed before training. **Not passed.***

Five models, each asked with 0 to 3 earlier meetings with the same person, and with three meetings that belong to a stranger.

| What it remembers | Practice world | Exam world (95% range) | Each model in the exam | Size of guesses | Match in direction |
| --- | --- | --- | --- | --- | --- |
| Nothing | 0.10 | −0.035 (−0.045 to −0.025) | −0.02, −0.05, −0.05, −0.01, −0.05 | 0.19 | 0.01 |
| 1 meeting | 0.36 | −0.142 (−0.172 to −0.112) | −0.20, −0.16, −0.12, −0.07, −0.17 | 0.43 | 0.05 |
| 2 meetings | 0.43 | −0.178 (−0.211 to −0.146) | −0.23, −0.22, −0.14, −0.10, −0.20 | 0.45 | 0.03 |
| 3 meetings (the exam) | 0.47 | −0.198 (−0.230 to −0.166) | −0.24, −0.24, −0.16, −0.13, −0.23 | 0.46 | 0.02 |
| A stranger's 3 meetings | −0.28 | −0.214 (−0.245 to −0.184) | −0.27, −0.25, −0.17, −0.14, −0.24 | 0.46 | 0.00 |
| Chapter 2, five kinds, no memory | | −0.049 (−0.062 to −0.036) | −0.04, −0.11, −0.04, −0.02, −0.03 | 0.22 | 0.01 |
| Knows the rules, not the person's kind | | 0.54 | | 0.72 | 0.73 |

The rule's three lines:

1. **Above 0: no.** The whole range is below it.
2. **Own meetings beat a stranger's: no.** The gap is 0.016, and it could be luck (−0.003 to 0.035).
3. **In every model: yes,** but by 0.01 to 0.03, which is too small to matter.

By the wording fixed in advance: **watching someone first did not help with people from another world.**

- **In the practice world, memory worked.** The score rose from 0.10 to 0.47 after three meetings and fell to −0.28 with a stranger's. An ideal observer went from 0.06 to 0.68. So the model had learned to work out who it was facing.
- **In the exam world, memory did harm.** Three meetings scored 0.163 lower than none (0.137 to 0.189). Its guesses more than doubled in size, and their direction stayed at chance. With $S = 2cb - b^2$ and $c \approx 0$, all that is left is the cost of being bold: $-0.46^2 = -0.21$. Chapter 2 made the model humbler, not wiser. A memory made it **bolder, not wiser**.
- **The sharper swap** (beside the rule): meetings with a stranger of the same kind scored 0.020 higher than with a stranger of another kind, which could be luck (−0.001 to 0.041).
- **When the robot only goes on or stops** (beside the rule): −0.024 with no memory and −0.142 with three meetings. Here the right memories did beat a stranger's, by 0.044 (0.026 to 0.061). So a little of what it had learned carried over, but not enough to make up for the boldness.
- **No driving test.** The plan allowed it only after a pass. Seeds from 5,000,000 are unused.
- **Rechecked:** a separate script (`scripts/recheck_memory_exam.py`) differs by less than 0.01 for every model and gives the same answers.

**My prediction was wrong.** I expected the stranger swap to hurt clearly in the exam world, and memory to help a little.

### Which people it got wrong

*Worked out after seeing the result, to describe it. Average of the five models.*

| How they react | True change after 3 s | Guess, no memory | Guess, own 3 meetings | Guess, a stranger's | Direction, none → own |
| --- | --- | --- | --- | --- | --- |
| Step aside | 0.62 m | 0.09 m | 0.26 m | 0.25 m | −0.05 → −0.09 |
| Wait | 0.69 m | 0.09 m | 0.28 m | 0.23 m | 0.09 → 0.18 |
| Carry on | 0.16 m | 0.09 m | 0.18 m | 0.25 m | −0.03 → 0.01 |

(People who carry on still change a little, because they avoid the others.) The model picked up something from the meetings: it expected less from people who had carried on before than a stranger's memories suggested, and its direction was a little better for people who wait, the kind closest to the "slowers" it grew up with. For people who step aside, the most common kind, it guessed bigger changes that pointed, on average, slightly the wrong way. One reading that fits, not tested: it treats every new behaviour as the nearest of its five old ones.

### Pretend visitors on the demo page

*Beside the plan. One model, scripted visitors with one habit each, four crossings, 8 or 12 visitors per habit.*

By the fourth crossing, remembering a visitor made the guess 1.5 s ahead at most 6 cm better than not remembering them, when the errors were 21 to 90 cm, and for some habits it made no difference. So the page does not claim that the robot learns you.

All of this is in simulation, so it says nothing yet about real people.

## The crossing: does expecting reactions get a robot through a crowd?

A new direction, with no trained model. The robot uses a simple rule for how people make way, in a crowd that follows different rules. The plan, the rule fixed in advance and every number are in [the plan](plans/the-crossing.md).

**Passed, but only just** (28 December 2026, 1,000 crossings nobody had used, seeds from 6,000,000, 100 people). The robot the rule was about, which also pays a price for pushing people, hit someone in 8.1% of crossings against 10.2% for "everyone keeps walking" (−2.1 points, −4.1 to −0.1) and took as long. The same robot without the price did better on every count: 6.9% (−3.3 points, −5.4 to −1.2) and 0.41 s faster. The price was meant to make it more polite and did not, so the demo does not use it.

**Then three fixes more than halved the bumps** (28 December 2026, 2,000 crossings nobody had used, from 3,000,000, 100 people, the page's own code). The robot now expects people to make way for each other, plans every 0.1 s instead of every 0.3 s, and counts bumps far ahead for less. It hit someone in 3.1% of crossings against 6.9% before (−3.8 points, −5.0 to −2.6) and was 0.24 s faster.

**The second question got a no.** Against the same new robot expecting no reactions, bumps fell by 0.8 points, but the range includes zero (−1.8 to 0.2), so that could be luck. The 0.55 s saved is clear. In a packed crowd (600 crossings, 140 people, beside the rule) expecting reactions helped with both: −3.5 points (−6.2 to −1.0) and −0.84 s.

**Not passed: do the fixes hold up in crowds that move by other rules?** (28 December 2026, 1,000 unused crossings in each, from 5,000,000, 5,100,000 and 5,200,000, 100 people, robot unchanged.) The rule asked for clearly fewer bumps than the old robot in all three. People who judge the time to a collision: 1.7% against 2.6% (−0.9 points, −2.1 to 0.3), which could be luck. People who look for gaps: 2.5% against 4.1% (−1.6, −3.1 to −0.1). An unpredictable crowd: 6.3% against 12.5% (−6.2, −8.3 to −4.1). The new robot was 0.2 to 0.3 s faster in each.

Expecting reactions saved 0.7 to 0.95 s in every crowd, and clearly prevented bumps only among the people who look for gaps.

**Among recorded people: one no and one yes** (28 December 2026, seven runs of the Jülich crossing recordings, 357 moments, 1,148 trips, rules fixed first). Expecting people to avoid each other makes the robot's guess of where real people will be 1.5 s later *worse*: 0.345 m off against 0.320 m for "they walk straight on" (2.5 cm, 2.0 to 3.0). In our own crowd, played back, it is 3.0 cm better. The page's robot still hit someone on fewer trips than the first version: 56.3% against 61.1% (−4.9 points, −7.7 to −2.0). Recorded people cannot react, which is why both are high. In 2.5% and 3.5% of trips the robot went into a wall; leaving those out changes neither answer.

**A rule learned from recordings: three yeses, the last only just** (28 December 2026, seven unused Jülich runs, 345 moments, 1,054 trips, rules fixed first). Measuring people's direction over 1 s instead of 0.3 s, and expecting them to take on the pace of those ahead, misses by 31.6 cm at 1.5 s, against 34.6 cm for straight on (−3.1 cm, −4.1 to −2.1) and 39.5 cm for the page's avoiding rule. Following adds 1.2 cm to the longer look (0.7 to 1.6). The robot hit someone on 50.5% of trips against 53.4% (−2.9 points, −5.9 to −0.1; by a simpler count p = 0.052). In practice in the simulated crowds the same rule was worse, 15.3% against 4.7% in the unpredictable one, so the page keeps its robot.

**A crowd that walks like the recorded people: yes, no, no** (28 December 2026, 2,000 crossings from 8,000,000 and 800 packed ones from 8,100,000, rules fixed first). `Lifelike` matches four recordings it was not tuned to with a distance of 0.56, where the older crowds are at 1.6 to 16.6. In it the page's robot bumped into someone in 2.1% of crossings, the first version in 3.4% (−1.2 points, −2.15 to −0.20). The rule learned from real people did not beat the page's rule: 2.7% (+0.55, −0.35 to 1.45), and packed 5.2% against 3.4%. Expecting reactions saved 0.45 s but did not clearly prevent bumps (−0.55, −1.50 to 0.40). A better prediction of where people go did not make a better driver.
