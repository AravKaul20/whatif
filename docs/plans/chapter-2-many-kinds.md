# Chapter 2: Many Kinds of People. Plan and Pass Rule

**Question:** how much variety does a robot need to grow up with before it can read a stranger?

*Changed on 27 December 2026, before any model was trained: one kind against five became a ladder of 1, 2, 3, 4 and 5 kinds, with five models on each step. Arav handed over the decisions, so this runs without stopping to ask.*

**Why ask:** the model in chapter 1 learned from one kind of person. In a world with other people its reaction score fell from 0.39 to −0.17, where 0 means "nobody reacts". Maybe it memorised one rule because it only ever saw one. Training on many made-up worlds so that the real one looks like just another variation is called **domain randomisation**, and it is a common trick in robotics.

**Whatever happens, this is a result about simulated people.** It cannot show that the model understands real ones.

## The ladder

| Kinds of people in training | Models |
| --- | --- |
| 1, 2, 3 or 4 | Five on each step. The kinds rotate, so every kind is used equally often on every step |
| 5 | Five, which differ only in the luck of training |

All 25 have the same model, size, number of steps, scene layout and random robot plans. The settings (below) vary from person to person on every step, so the ladder changes only the number of kinds. The three chapter 1 models are shown beside it: one kind, with fixed settings.

The five kinds:

1. **Turner:** the chapter 1 rule.
2. **Slower:** keeps their line and slows down, so the robot passes first.
3. **Hurrier:** speeds up to pass in front.
4. **Same-sider:** always moves to the same side, whichever side the robot is on.
5. **Curious:** drifts a little towards the robot.

In every kind, about half never notice the robot, as in chapter 1. Three settings also vary from person to person: how much space they want (0.8 to 2.5 m), how early they react (1 to 3.5 s ahead) and how strongly.

**The exam world is `street.py`,** unchanged. Its people are pushed away by where the robot is *now*, stop and wait, or carry on. None of the five kinds is pushed that way or stops to wait. "Slower" comes closest to waiting, but never stops. I know the exam's rules while writing the five kinds, so they are fixed in this file first.

## Variety has a price

Also checked before training, by replaying the simulation (no model):

- Someone who knows all five rules and who has noticed the robot, but not which kind each person is, scores only about **0.10** in the five-kinds world. (Added afterwards: this is not a ceiling. Several trained models scored up to 0.18 there. Why was not checked.) The kinds do opposite things, so the average guess is timid. To do better, a model has to spot the kind from someone's first second.
- Believing the wrong kind is costly. Treating a hurrier as a slower scores −2.23, and a turner as a hurrier −0.83. Saying "nobody reacts" scores 0.

So variety could work in two ways. It could teach the model to **read** people, or only to be **humble**: to stop making bold wrong guesses. The two look different. Boldness is the size of the changes the model predicts, divided by the size of the true ones (1 is as big as the truth, 0 is no change at all). A humble model has a score near 0 and low boldness. A model that reads people has a score clearly above 0.

## Could it work at all?

Checked before planning, with no training, on 240 practice streets (`scripts/reaction_exam.py`, `results/reaction_exam_trial.json`):

| Random robot plans | Reaction score (95% range over streets) |
| --- | --- |
| Someone who knows this world's rules | 0.57 (0.52 to 0.61) |
| One kind, average of three models | −0.17 (−0.23 to −0.12) |
| One kind, each model | −0.11, −0.21, −0.21 |

So there is plenty to gain, and the exam can measure it: the ranges are about 0.1 wide. The 0.57 is generous. It knows where everyone is going and who has noticed the robot, which a model has to guess.

## The pass rule

600 streets nobody has used (seed 2,000,000), 7 people each, random robot plans, people within 4 m. Run once.

**Pass** if both hold for step 5:

1. The score, averaged over its five models, has its whole 95% range above 0.
2. Each of the five scores higher than the best chapter 1 model.

**The ladder question,** answered separately: does more variety help? Yes if step 5 minus step 1, each averaged over five models, has its whole 95% range above 0. Every step is shown, with every model as a dot.

**Humble or not:** if the ladder question is a yes but the pass fails, and step 5 is less bold than step 1, the result is described as "variety made the model humbler, not wiser".

**How a pass may be described**, fixed now:

- Below 0.28 (half of what is reachable): "variety fixed part of the problem".
- 0.28 or more: "variety fixed most of the problem".

**If it fails:** "learning from more kinds of people was not enough". That goes on the demo page and in the README just as clearly as a pass would.

Reported beside it, but not part of the rule: the score when the robot only goes on or stops, every model's score on each of the five kinds, and boldness.

## Does it drive better?

Only if the exam is passed. If the model still gets reactions wrong, driving would cost over an hour of GPU time and answer nothing new.

600 other unused streets (seed 3,000,000). Three planners: "keeps walking", step 5 models without the plan, and with it, three models of each (the first three of the five).

- **Main question:** with the plan, are there fewer collisions than without it, or is it quicker? One of the two must have its whole 95% range on the better side, and the other must not be clearly worse. In chapter 1 the plan made collisions worse by 2.0 points.
- **The old gate, unchanged:** fewer collisions than "keeps walking", in every model, without taking longer.

## Tasks

- [x] **1. The exam.** Script and tests, tried on practice streets.
- [x] **2. The five kinds.** Add them to the toy world, tests first: replays are exact, nobody reacts before the robot moves, each kind does what it says, and the chapter 1 world still gives exactly the same scenes. CPU only.
- [x] **3. Check the new world.** Estimate the best possible score in it, and check that people move at human speeds. Never look at the exam world here. CPU only.
- [x] **4. Train.** 25 models with the plan (`scripts/train_kinds.py`). GPU.
- [x] **5. The exam,** once. **Not passed.** A few minutes.
- [ ] **6. If passed:** train three models without the plan, then drive. **Not done, because the exam was not passed.**
- [x] **7. Write it up,** update the demo page and README, and publish.

## Rules that must not bend

- The model never trains on `street.py`, and nothing is tuned after seeing an exam score.
- Seeds from 2,000,000 and 3,000,000 are used once.
- If the exam is failed, it stays failed. Trying again with other kinds until something passes would make the exam worthless.

**What I expect:** the ladder question is a yes and the pass is a narrow miss or a narrow pass. Variety should cure the bold wrong guesses quickly, after two or three kinds, and then stop helping.

**What happened, 28 December 2026:** the ladder question was a yes. The pass was a miss, and not a narrow one: the whole range is below zero. See [EXPERIMENTS.md](../EXPERIMENTS.md).
