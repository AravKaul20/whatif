# Chapter 2: Many Kinds of People. Plan and Pass Rule

**Question:** if a model learns from many kinds of simulated people, does it predict the reactions of a kind it has never seen?

**Why ask:** the model in chapter 1 learned from one kind of person. In a world with other people its reaction score fell from 0.39 to −0.17, where 0 means "nobody reacts". Maybe it memorised one rule because it only ever saw one. Training on many made-up worlds so that the real one looks like just another variation is called **domain randomisation**, and it is a common trick in robotics.

**Whatever happens, this is a result about simulated people.** It cannot show that the model understands real ones.

## The two sides

Both have the same model, size, number of steps, scene layout and random robot plans. Only the people differ.

| | People in training |
| --- | --- |
| **One kind** | The three chapter 1 models with the plan, already trained. Everyone who notices the robot turns away from where it will be, and slows down |
| **Many kinds** | Five kinds, equally common, each with its own settings |

The five kinds:

1. **Turner:** the chapter 1 rule.
2. **Slower:** keeps their line and slows down, so the robot passes first.
3. **Hurrier:** speeds up to pass in front.
4. **Same-sider:** always moves to the same side, whichever side the robot is on.
5. **Curious:** drifts a little towards the robot.

In every kind, about half never notice the robot, as in chapter 1. Three settings also vary from person to person: how much space they want (0.8 to 2.5 m), how early they react (1 to 3.5 s ahead) and how strongly.

**The exam world is `street.py`,** unchanged. Its people are pushed away by where the robot is *now*, stop and wait, or carry on. None of the five kinds is pushed that way or stops to wait. "Slower" comes closest to waiting, but never stops. I know the exam's rules while writing the five kinds, so they are fixed in this file first.

**A limit:** many kinds also means more varied settings. A pass will not say which of the two helped.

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

**Pass** if both hold:

1. The many-kinds score, averaged over three models, has its whole 95% range above 0.
2. Each many-kinds model scores higher than the best one-kind model.

**How a pass may be described**, fixed now:

- Below 0.28 (half of what is reachable): "variety fixed part of the problem".
- 0.28 or more: "variety fixed most of the problem".

**If it fails:** "learning from more kinds of people was not enough". That goes on the demo page and in the README just as clearly as a pass would.

Reported beside it, but not part of the rule: the score when the robot only goes on or stops, the score in the many-kinds world itself, and forecast error against "keeps walking".

## Does it drive better?

Only if the exam is passed. If the model still gets reactions wrong, driving would cost over an hour of GPU time and answer nothing new.

600 other unused streets (seed 3,000,000). Three planners: "keeps walking", many kinds without the plan, and many kinds with it, three models of each.

- **Main question:** with the plan, are there fewer collisions than without it, or is it quicker? One of the two must have its whole 95% range on the better side, and the other must not be clearly worse. In chapter 1 the plan made collisions worse by 2.0 points.
- **The old gate, unchanged:** fewer collisions than "keeps walking", in every model, without taking longer.

## Tasks

- [x] **1. The exam.** Script and tests, tried on practice streets.
- [ ] **2. The five kinds.** Add them to the toy world, tests first: replays are exact, nobody reacts before the robot moves, each kind does what it says, and the chapter 1 world still gives exactly the same scenes. CPU only.
- [ ] **3. Check the new world.** Estimate the best possible score in it, and check that people move at human speeds. Never look at the exam world here. CPU only.
- [ ] **4. Train.** Three models with the plan. GPU, about 3.5 minutes each going by chapter 1.
- [ ] **5. The exam,** once. A few minutes.
- [ ] **6. If passed:** train three models without the plan (about 10 minutes), then drive. Chapter 1's driving took about 70 minutes on the GPU.
- [ ] **7. Write it up,** update the demo page and README, and show Arav before anything goes public.

**GPU time in all:** about 15 minutes if the exam is failed, about an hour and a half if it is passed. Ask CAVEAT first.

## Rules that must not bend

- The model never trains on `street.py`, and nothing is tuned after seeing an exam score.
- Seeds from 2,000,000 and 3,000,000 are used once.
- If the exam is failed, stop and talk to Arav. Trying again with other kinds until something passes would make the exam worthless.

**What I expect:** better than −0.17, because the model should learn that people differ and guess less boldly. Whether it gets clearly above 0 is a coin toss. A model that learns "I can't tell" scores about 0, and that would be a fail.
