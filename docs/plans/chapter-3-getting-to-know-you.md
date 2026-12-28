# Chapter 3: Getting to Know You. Plan and Pass Rule

**Question:** can a robot learn who it is facing by watching them first?

*Written on 28 December 2026, before any model was built or trained. Arav said yes to a third chapter after chapter 2 failed.*

**Why ask:** in chapter 2, meeting more kinds of people made the model humbler, not wiser. One possible reason is that a stranger's first second says almost nothing about what they will do. Two people can look the same and do opposite things. So this time the robot gets a **memory**: up to three earlier meetings with the same person, watched from start to finish. Working out a new rule from a few examples, without any further training, is called **in-context learning**.

**A change from the first idea.** I first suggested one small move, then watching the response. The check below shows a whole earlier meeting tells you much more than one second of watching, so the robot remembers meetings instead.

**Whatever happens, this is a result about simulated people.**

## Could it work at all?

Checked before planning, with no training. An ideal observer knows the five rules of the practice world, but not who it is facing (`scripts/know_you_ideal.py`, 960 people, 0 means "nobody reacts", 1 is perfect):

| What it has seen of this person | Reaction score |
| --- | --- |
| Nothing | 0.06 |
| One meeting, the first second after the robot moves | 0.32 |
| One whole meeting | 0.52 |
| Three whole meetings | 0.68 |
| Three whole meetings with **someone else** | −0.08 |

In the exam world, on 240 practice streets, someone who knows the rules scores 0.57. Someone who also knows what kind of person each one is scores 0.90. So there is a lot to gain in both worlds, if a model can learn to do it.

## What changes, and what does not

- **Same:** the five kinds of people, their settings, the robot's random plans, the size of the model, 6,000 training steps, and five models that differ only in luck.
- **New:** the model also gets 0, 1, 2 or 3 earlier meetings with the same person, each number equally often in training. A meeting is 4 seconds: where the person and the robot went, and the person's head.
- **What stays the same about a person** between meetings: their speed, kind, settings, favourite side, and whether they notice robots. Their wobble, glances and starting point are new each time.

The same model with 0 meetings is the comparison without a memory, so nothing else can explain a difference.

## The exam

600 streets nobody has used (seed 4,000,000) in `street.py`, unchanged, 7 people each, random robot plans, people within 4 m. Each person has met the robot three times before, on other streets, each time coming within 4 m of it at the moment it changed its plan. They keep their speed, kind, patience and how strongly they are pushed. Run once.

**The stranger swap.** Each person is graded twice: with their own three meetings, and with three meetings that belong to someone else. Everything else is the same. If the model really learns who it is facing, the wrong memories must hurt. If it only likes having more to look at, they will not.

**Pass** if all three hold, with three meetings:

1. The score with their own meetings, averaged over the five models, has its whole 95% range above 0.
2. Own meetings minus a stranger's, averaged over the five models, has its whole 95% range above 0.
3. Each of the five models scores higher with the right person's meetings than with a stranger's.

**How the result may be described**, fixed now:

- Pass, score 0.45 or more (half of the 0.90 above): "it learns who it is facing".
- Pass, below 0.45: "it learns something about who it is facing".
- 2 and 3 hold but 1 fails: "it can tell people apart, but not well enough to predict them".
- Otherwise: "watching someone first did not help with people from another world".

Reported beside it, but not part of the rule: scores with 0, 1, 2 and 3 meetings, the size of the guesses and how well their direction matches, go-or-stop plans, the five chapter 2 models that met all five kinds, and the same tests in the practice world with new people.

**Added before any model had finished training:** a stranger also walks at another speed, so losing to the stranger swap does not prove the model reads *behaviour*. A rehearsal with an untrained model showed a tiny gap too. So two sharper swaps are reported beside the rule: three meetings with a stranger of the **same kind** (steps aside, waits or carries on), and with a stranger of **another kind**. If the model learns how people react, the same kind should help almost as much as the person themselves. The rule itself has not changed.

## Does it drive better?

Only if the exam is passed. 600 other unused streets (seed 5,000,000). The planner with memory against the same planner without, and against "keeps walking". The main question is whether memory gives fewer collisions without taking longer, or a quicker trip without more collisions. One of the two must have its whole 95% range on the better side, and the other must not be clearly worse.

## Tasks

- [x] **1. Check that it could work.** No training.
- [x] **2. Meetings in the practice world,** tests first. The chapter 1 and 2 worlds must not change.
- [x] **3. The memory,** tests first: it is not used when there are no meetings, empty places are ignored, and the prediction still never looks ahead at the robot.
- [x] **4. The exam and its grading script,** tried on practice streets with an untrained model.
- [x] **5. Train** five models. GPU, after asking CAVEAT.
- [x] **6. The exam,** once, then a separate recheck. **Not passed.**
- [ ] **7. If passed:** drive. **Not done, because the exam was not passed.**
- [x] **8. Write it up,** let visitors be remembered on the demo page, and publish.

## Rules that must not bend

- The model never trains on `street.py`, and nothing is tuned after seeing an exam score.
- Seeds from 4,000,000 and 5,000,000 are used once.
- If the exam is failed, it stays failed.

**What I expect:** a clear gain in the practice world. In the exam world I expect the stranger swap to hurt, but the score to stay well below 0.45, because the model has to recognise reactions it has never seen.

**What happened, 28 December 2026:** the first half was right and the second was wrong. Memory worked in the practice world (0.10 to 0.47). In the exam world it made the guesses bigger but no better, so the score fell from −0.03 to −0.20, and the stranger swap hardly mattered. See [EXPERIMENTS.md](../EXPERIMENTS.md).
