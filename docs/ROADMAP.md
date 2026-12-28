# Roadmap

Five stages. Each ends with something finished that you could show someone, and a gate: a test that has to pass before the next stage starts.

There are no dates here. Set them once Stage 1 shows how long training takes on your machine.

**New direction, 27 December 2026.** Arav wants this as a portfolio piece, and the original idea is not supported so far. So the question is now: *how can you tell if a robot really understands people, or only looks like it does?* The plan is to run the Stage 2 gate once, build a demo of three robots on the same street, and write up what worked, what broke and why. Stages 3 and 4 are on hold.

**Chapter 2, 28 December 2026: not passed.** Learning from up to five kinds of simulated people raised the score with new people from −0.24 to −0.06, but still below "nobody reacts". The models got humbler, not wiser: their guesses shrank by half and never pointed the right way more often. Plan and rule: [plans/chapter-2-many-kinds.md](plans/chapter-2-many-kinds.md). Results: [EXPERIMENTS.md](EXPERIMENTS.md).

**Chapter 3, 28 December 2026: not passed.** Can the robot learn who it is facing by watching them first? In the practice world yes: the score rose from 0.10 to 0.47. With people who follow new rules, memory made the guesses bigger but no better, and the score fell from −0.03 to −0.20. The models got bolder, not wiser. Plan and rule: [plans/chapter-3-getting-to-know-you.md](plans/chapter-3-getting-to-know-you.md). Results: [EXPERIMENTS.md](EXPERIMENTS.md).

**The crossing, 28 December 2026: the robot works.** Arav's idea, and now the main demo: pick where a robot starts and where it goes, and it finds a way through a busy crowd. It uses a simple rule for how people react, not a trained model. The first version passed its test, but only just. Three fixes then cut the crossings with a bump from 6.9% to 3.1% in simulation. With them, expecting reactions still saves half a second, but clearly prevents bumps only in some crowds. In three crowds that move by other rules, the fixes clearly helped in two. The rule asked for all three, so that test was not passed, but the robot did not fall apart in any of them. Among recorded real people it still hit fewer than the first version, but its rule for how people avoid each other turned out to be wrong about them. A rule learned from the recordings reads real people better on unused runs, but in a new crowd that walks like the recorded people it did not drive better, so the demo does not use it. The demo now starts with that crowd. Plan and result: [the-crossing.md](plans/the-crossing.md).

## Stage 0: a toy world with a rewind button (done)

One person and one robot in simulation. The same person can be replayed with a different robot plan, so the true reaction is known.

- [x] Toy world, body model, prediction model, grading, tests
- [x] First comparison of dots, head and body, with one random seed
- [x] Tools for cutting real recordings into scenes
- [x] Comparison script for real data, tested on a stand-in file
- [x] Repeat the comparison with three seeds and longer training on a GPU

**Gate:** the head model beats the dots model on reactions with every seed. We planted that clue, so a working setup has to find it. Results are in [EXPERIMENTS.md](EXPERIMENTS.md).

## Stage 1: real people, real robot

Use THÖR-MAGNI: motion capture of people sharing a room with a moving robot, with head direction recorded.

- [x] Download the data and write its loader
- [x] Run the four-model comparison, testing on days the model never saw
- [x] Run the placebo checks
- [x] If the gain is unclear, pretrain with other people standing in for the robot

**Gate:** seeing the robot's plan lowers the score, the 95% range stays above zero, and the gain is close to zero for people who never see the robot.

**Result, 24 December 2026:** not passed. The head helps forecasting by about 6%. The robot's plan does not reliably help, with or without pretraining. Grading close encounters on their own did not change that. A later check showed that this test is too weak to settle H1: it also missed a made-up reaction where everyone in the robot's way stepped 0.6 m aside. So the plan result says nothing about whether people react. Training on more varied robot plans did not fix that, and neither did much more practice at close encounters. When people walk perfectly straight, the same model does find the reaction, so real movement hides it. A simpler test without a trained model does find the planted reactions, down to 0.3 m, but has not been used on real reactions yet. Details are in [EXPERIMENTS.md](EXPERIMENTS.md). Decide what to do before starting Stage 2.

**Added 27 December 2026:** a simple count, without a trained model, does show that people make room for the robot in Scenario 3: 61.6% end up further to the side away from it, against about 48% by luck. It holds when the robot was not being steered. The gate is still not passed, because this may be a reaction to the robot being there and not to its plan. A second count then looked at moments when the robot changed course. People showed no sideways response to that (51.4%, against about 50.5% by luck), although the test would have found one of 0.1 m. So these recordings do not support H1, and settling it needs other data.

**Closed 27 December 2026 with H1 not supported.** No open recordings we found can settle it (see [DATA.md](DATA.md)). Arav decided to go on to Stage 2 in simulation without the gate being passed.

**What you would have:** the first real answer to H1 and H2.
**Build plan:** [plans/stage-1-real-people.md](plans/stage-1-real-people.md)

## Stage 2: the robot plans

Put a planner on top. It tries many paths, imagines each one, and picks the best: the same method (CEM) as pushblock-mbrl.

- [x] A second simulator whose people follow different rules from the toy world
- [x] CEM planner that scores paths by progress, closeness to people, and how much the imagined futures disagree
- [x] Compare against three planners: everyone keeps walking, our model without the plan, and our model with it

**Gate:** fewer collisions than "everyone keeps walking", without taking longer to arrive.

**Result, 27 December 2026:** not passed. On 600 streets the model with the robot's plan hit someone on 4.8%, against 6.7% for "everyone keeps walking". That gap could be luck, and it took 0.26 s longer. The model without the plan did better, at 2.8%, but was just as slow. Details are in [EXPERIMENTS.md](EXPERIMENTS.md).

**What you would have:** a complete system, from prediction to action.
**Known limit:** simulated people move by simple rules. A win here shows the planner works, not that it is safe around real people.
**Build plan:** [plans/stage-2-the-robot-plans.md](plans/stage-2-the-robot-plans.md)

## Stage 3: whole bodies

Move from head direction to all 22 joints.

- [ ] Learn how bodies move from a large motion collection first
- [ ] Fine-tune on HARPER: 17 people with a Boston Dynamics Spot, full body
- [ ] Compare dots, head, legs and body

**Gate:** bodies move plausibly. Bone lengths hold steady and feet do not slide more than in the real recordings.

**What you would have:** the complete answer to H2, and the visual demo.
**Known limit:** HARPER is small, and 10 of its 15 actions involve touching the robot. It is not a walking dataset.

## Stage 4: longer futures and crowds

- [ ] Predict 10 seconds or more by feeding predictions back in
- [ ] Fix the drift that causes, using Fréchet Forcing's idea: long predictions should keep the statistics of real motion
- [ ] Compare against the cheap fix, which is adding noise to the history
- [ ] Several people at once

**Gate:** at 10 seconds, the drift fix beats the cheap fix.

## Stage 5: demo and write-up

- [ ] Drag the robot's path and watch everyone's imagined futures change
- [ ] A paper-style write-up with every result, including the failures
- [ ] A fresh search for new work before claiming anything is new

## If something slips

Stages 0 to 2 make a complete project. Cut Stage 4 first, then Stage 3.
