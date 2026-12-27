# Decisions

Add a row whenever a choice would be hard to guess from the code.

| Date | Decision | Why |
| --- | --- | --- |
| 2026-12-22 | The question is about reactions to a changed plan, not whether bodies help forecasting | The second is already answered by several papers |
| 2026-12-22 | Start with THÖR-MAGNI, not JRDB-Pose3D or InterHuman | It has a moving robot and head direction, and is open. JRDB's robot is often still, and InterHuman is not about walking |
| 2026-12-22 | Predict stick figures, not video | Small enough for a laptop, and the head and body stay easy to test separately |
| 2026-12-22 | Add a "face" point to the 22 joints | Joint positions alone do not show which way a head is turned |
| 2026-12-22 | One causal transformer that predicts all 3 seconds at once | It cannot use the plan early, and there is no drift inside 3 seconds. Longer futures wait for Stage 4 |
| 2026-12-22 | Train with CRPS and one shared random vector | Each future takes one pass, and spread is trained to match error. The idea comes from [weather forecasting](https://arxiv.org/abs/2506.10772) |
| 2026-12-22 | Every model has the same size and the same training targets. Only the inputs differ | Otherwise a gain could come from a bigger model |
| 2026-12-22 | In the toy world, nobody moves aside until 2 seconds before a near miss, and every scene starts earlier than that | Otherwise some people have already begun to dodge, so the path reveals who noticed the robot and the head has nothing to add |
| 2026-12-22 | Rescale every body coordinate before the model sees it | The face moves about 10 cm and the robot is metres away. Without rescaling, the head model scored the same as dots |
| 2026-12-22 | The body counts for 0.2 in the training loss | It has 69 numbers per frame and the path has 2. At equal weight, the body crowded out learning about reactions |
| 2026-12-22 | Toy training gets new scenes every 150 steps | Repeating the same 20,000 scenes led to some memorising |
| 2026-12-22 | THÖR-MAGNI is still split by day, although the same helmet numbers appear on several days | The numbers belong to helmets, not people. The four May days have 9, 7, 7 and 7 helmets, which is 30, and the dataset has 40 people over 5 days. That fits different people each day, though the authors never say so outright |
| 2026-12-22 | `train_real.py` prints every result for all scenes together and for each scenario on its own | Some people in Scenario 4 were told to follow the robot, which would look like a reaction. Scenario 4 was recorded on one day, so its numbers rest on a single trained model of each kind, and its 95% range is narrower than it should be |
| 2026-12-24 | Pretraining leaves out pairs who walk together, and the real robot is left out of Scenarios 1 and 2 | Companions walk in step, so they would teach following, not reacting. The robot is parked in Scenarios 1 and 2, and leaving it out keeps the second round of training on exactly the same scenes as the first comparison |
| 2026-12-24 | "Close encounter" means the robot's plan would come within 1.5 m of the person if they kept walking as they were. Fixed by counting scenes, before seeing any result | Scenario 3 has 774 such scenes from all 15 of its recordings. 1 m leaves 208. What the person really did next is not used, because that would pick scenes by the answer |
| 2026-12-25 | Before reading anything into "no reaction found", check that the same test finds a planted one | With everyone stepping 0.6 m aside, the Stage 1 comparison still found nothing, so its result on real people says nothing about H1 |
| 2026-12-25 | *Withdrawn the same day, see the next row.* The model has to change before more real data is used to answer H1 | With as much practice as in the toy world, it still missed the planted 0.6 m reaction, even on the days it trained on |
| 2026-12-25 | Judge a reaction score against what is reachable, never against the toy world's scores | Someone who knows the planted rule exactly would score about 0.11 with real walking, so the bar of 0.2 was out of reach. When people walk straight, the model finds the reaction (0.69 to 0.71), so the model is not the main problem |
| 2026-12-27 | First ask whether people move aside at all, with a simple count, and only then whether a model can predict it | The count finds a planted 0.3 m step in 96% of tries in Scenario 3, where the large model missed even 0.6 m. It is only tried on robots from other recordings until the rule and placebo for the real question are fixed |
| 2026-12-27 | Replace the "could not see the robot" placebo with two checks: the same robot at another time, and only moments when the robot was not being steered | Nobody in Scenario 3 and one person in Scenario 4 could not see the robot, so that placebo was empty. The change was made and committed before looking at how anyone moved |
| 2026-12-27 | Treat "people make room for the robot" as shown in these recordings, but H1 as still open | 61.6% end up further away against about 48% by luck, and 59.8% when the robot was not being steered. It is as strong for a slow or standing robot, so it may be the robot's presence and not its plan |
| 2026-12-27 | H1 is not supported by THÖR-MAGNI, and more training on it is not the way to settle H1 | People make room for the robot but show no sideways response when it changes course: 51.4% against about 50.5% by luck. The same test finds a planted response of 0.1 m in 94% of tries |
| 2026-12-27 | Do not use PeRoI or Zucker to test H1 | PeRoI has one 24-minute recording with a moving robot, and only about 20 real turns near 23 people. Zucker has six people, and its robots that turn do so because of them. Decided by counting, without looking at how anyone responded |
