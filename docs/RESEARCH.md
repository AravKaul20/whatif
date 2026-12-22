# The research question

**When a robot changes its plan, can a model predict how each person's path changes, and does seeing their head and body help?**

## Why this is still open

Four nearby questions already have answers. This project sits in the gap between them.

| Question | Status | Who |
| --- | --- | --- |
| Does the body help predict where someone will walk? | **Yes, already shown** | [Human Scene Transformer](https://arxiv.org/abs/2309.17209), [Social-Transmotion](https://arxiv.org/abs/2312.16168), [Social-Pose](https://arxiv.org/abs/2507.22742), [Legs Over Arms](https://arxiv.org/abs/2602.09076) |
| Does seeing bodies help a robot steer around people? | **Yes, already shown** | [HumAIN](https://arxiv.org/abs/2607.07357), [Social-Pose](https://arxiv.org/abs/2507.22742) |
| Can a robot plan better by imagining what its actions cause? | **Yes, already shown** | [NavThinker](https://arxiv.org/abs/2603.15359), [Seeing Beyond the Next Step](https://arxiv.org/abs/2611.07730) |
| Can a person's movement be predicted from the robot's planned action? | **Yes, for robot arms at a table** | [InteRACT](https://arxiv.org/abs/2311.12943) |
| Is the predicted *change* right when the robot does something else? | **Open for people, as far as I found** | Asked for robot arms by [WorldEcho](https://arxiv.org/abs/2608.24885) |
| Does the head or body help predict that change? | **Open, as far as I found** | This project |

"As far as I found" means a handful of searches on 22 December 2026. Search again before writing a paper.

### What the closest work does and does not do

- **NavThinker** (March 2026) learns a world model that takes the robot's action, and runs on a real Unitree Go2. It predicts people as paths, and grades those paths on held-out recordings from its simulator. It does not grade whether the predicted reaction to a different action is right.
- **Seeing Beyond the Next Step** (NeurIPS 2026) predicts each person's position and velocity after one short robot move. The authors say it cannot capture things like someone yielding a few seconds later.
- **Legs Over Arms** (February 2026) found that legs help forecasting most: 13% lower error on JRDB, against about 3% for the upper body. The robot's plan is not an input.
- **HumAIN** (July 2026) feeds body pose into a robot's path planner and reports better navigation. It learns which way to steer. It does not predict how people would respond to different plans.
- **WorldEcho** (August 2026) found that world models for robot arms follow familiar actions well and struggle with unfamiliar ones. That is the same worry, in a neighbouring field.

## Three predictions we can be wrong about

**H1. Reactions are predictable.** A model that sees the robot's plan predicts how paths change better than assuming nobody reacts.

**H2. The head matters more for reactions than for forecasting.** Legs show where someone is going. The head shows whether they have noticed you, and that decides whether they react at all.

**H3. Recordings mislead.** In a recording, a person drove the robot, and they steered around people. A model trained on that learns the driver's habits as well as people's reactions. It will be wrong when the robot does something the driver would not.

## What would prove the idea wrong

| Result | What it means |
| --- | --- |
| Seeing the plan does not beat hiding it on real data | H1 fails, or the data is too small. Try pretraining on people first |
| The plan "helps" just as much for people who never see the robot | The gain comes from reading the driver, not from reactions |
| Head and dots tie on reactions | H2 fails. The project becomes simpler: paths are enough |
| The planner does no better with our model than with "everyone keeps walking" | Better prediction did not matter for the robot |

Each of these is worth reporting.

## The hardest problem

A recording shows what happened. It never shows what the same person would have done if the robot had gone left instead. So on real data the true change is unknown, and no single check settles it.

We use three partial answers together:

1. **A toy world with a rewind button.** The true change is known, so we can check that the method works at all.
2. **Placebo checks on real data.** People who cannot see the robot, or are far from it, should not react.
3. **A separate simulator** for the planner, with people who follow rules our model never trained on.

The strongest answer would be a small experiment: the same robot, two scripted plans, chosen at random as each person walks past. Random choice removes the driver's habits. It needs a real robot, volunteers, and approval from the university's ethics board, so it is not in the plan yet.
