# The Crossing

**Goal:** a robot that finds its way through a busy crossing, from any side to any other, and takes into account that people react to it. You pick where it goes.

*Started 28 December 2026. Arav chose this over an article about chapters 1 to 3. It becomes the main demo, and the earlier work becomes "what I learned first".*

**Two limits, always stated:** the best route is the best one found in the time it had, not a proven optimum. The people are simulated.

## What is different from chapters 1 to 3

No trained model imagines the people. The robot uses a simple rule of its own: people look ahead to the closest moment and move away from where the robot will then be. The crowd in `crossing.py` works differently: people are pushed by where the robot is *now*, some stop and wait, some never make way, and some have not noticed it. So the robot's rule is never exactly right.

## First check: is it worth building?

Practice crossings only (seeds from 800,000), so these numbers are for deciding, not for claiming.

**Is there anything to gain?** 160 crossings, 100 people (`scripts/crossing_compare.py`). The two robots that "know" look inside the simulator:

| Robot | Hit someone | Time | People pushed off their way |
| --- | --- | --- | --- |
| Everyone keeps walking | 8.8% | 10.3 s | 42 m |
| Expects reactions | 3.8% | 10.0 s | 39 m |
| Expects reactions, and watches who makes way | 4.4% | 10.4 s | 43 m |
| Knows everyone's path, not their reactions | 3.1% | 10.3 s | 41 m |
| Knows everything | 0.6% | 9.1 s | 32 m |

**Does the honest version hold up?** 400 other crossings at each crowd size, compared with "everyone keeps walking" on the same crossings (95% range):

| People | Robot | Hit someone | Change in bumps, points | Change in time, s |
| --- | --- | --- | --- | --- |
| 60 | Everyone keeps walking | 3.8% | | |
| 60 | Expects reactions | 2.2% | −1.5 (−3.8 to 0.5) | −0.34 (−0.45 to −0.24) |
| 60 | And watches | 3.0% | −0.8 (−2.8 to 1.3) | −0.18 (−0.28 to −0.10) |
| 100 | Everyone keeps walking | 9.8% | | |
| 100 | Expects reactions | 6.0% | −3.8 (−7.3 to −0.3) | −0.42 (−0.59 to −0.27) |
| 100 | And watches | 5.0% | −4.8 (−7.8 to −1.8) | −0.01 (−0.16 to 0.15) |
| 140 | Everyone keeps walking | 24.2% | | |
| 140 | Expects reactions | 17.2% | −7.0 (−11.8 to −2.5) | −0.31 (−0.52 to −0.11) |
| 140 | And watches | 15.2% | −9.0 (−13.5 to −4.5) | 0.17 (−0.06 to 0.41) |

"People" is how many pass the middle in 34 seconds.

- **Yes, it is worth building.** Expecting reactions helps, and helps more as the crossing fills up.
- **The robot did not freeze** in any of these, so the freezing robot problem is not what makes the difference here.
- **Watching who makes way** is not clearly better than expecting the same from everyone. It may bump into fewer people but takes longer.
- **There is a lot left to gain:** knowing everything gets it down to 0.6%.

**A mistake found on the way:** in the first runs the robot started in the middle of the flow and stood still for a second to watch. About three quarters of all bumps were people walking into it there. Now anyone who would walk over the starting place in the first 2.5 seconds is left out.

## A price for pushing people

A robot that expects people to move could learn to drive at them. So it can be charged for every metre it expects to move someone off their way. Tried on 240 practice crossings with 100 people (`scripts/crossing_compare.py --push`), against the same robot with no price:

| Price per metre | Hit someone | Change in bumps, points | Change in time, s | Change in how far people were moved, m |
| --- | --- | --- | --- | --- |
| 0 | 7.9% | | | |
| 0.3 | 2.9% | −5.0 (−8.8 to −1.7) | 0.36 (0.19 to 0.54) | 3.4 (1.4 to 5.3) |
| 1 | 4.6% | −3.3 (−6.7 to 0.0) | 0.98 (0.75 to 1.21) | 8.2 (5.7 to 10.8) |
| 3 | 2.1% | −5.8 (−9.2 to −2.5) | 2.61 (2.24 to 3.00) | 24.1 (19.7 to 28.8) |

**It made the robot more careful, not more polite.** It bumped into fewer people, but it took longer, and in the end people were moved further, not less. One possible reason, not tested: a robot that stays longer in a crowd disturbs more people, and they disturb each other. The page and the final test use a price of 0.3.

## The final test

*Written before running it.* 1,000 crossings nobody has used (seeds from 6,000,000), 100 people, once:

```
python scripts/crossing_compare.py --scenes 1000 --people 100 --seed 6000000 --out results/crossing_final.json \
    --robots "everyone keeps walking" "expects reactions" "expects reactions, with a price"
python scripts/grade_crossing.py results/crossing_final.json
```

**The robot that expects reactions, with a price, passes if both hold** against the robot that assumes everyone keeps walking, on the same crossings:

1. It hits someone in fewer crossings, and the whole 95% range of the difference is below zero.
2. It is not clearly slower: the 95% range of the difference in time does not lie wholly above zero.

Reported beside the rule, and unable to change it: the same robot without a price, and how far people were moved.

**Result, 28 December 2026: passed, but only just.**

| Robot | Hit someone | Time | People moved | Change in bumps, points | Change in time, s | Change in people moved, m |
| --- | --- | --- | --- | --- | --- | --- |
| Everyone keeps walking | 10.2% | 10.61 s | 47.3 m | | | |
| Expects reactions | **6.9%** | **10.20 s** | **43.4 m** | −3.3 (−5.4 to −1.2) | −0.41 (−0.51 to −0.31) | −3.9 (−5.2 to −2.7) |
| Expects reactions, with a price (the one the rule is about) | 8.1% | 10.59 s | 46.8 m | −2.1 (−4.1 to −0.1) | −0.02 (−0.12 to 0.08) | −0.5 (−1.7 to 0.7) |

- **Expecting reactions helps.** Both robots that do it hit fewer people than the one that does not.
- **The pass itself is thin.** A second calculation counts only the crossings where exactly one of the two robots hit someone: 64 against 43. If both robots were equally good, a split at least that uneven would come up about 5% of the time ($p = 0.053$). For the robot without a price it is 74 against 41 ($p = 0.003$).
- **The price did not do its job.** Without it the robot was 0.39 s faster (0.30 to 0.48) and people were moved 3.5 m less (2.4 to 4.5). Its better bump rate in practice did not hold up: here it hit someone 1.2 points more often, which could be luck (−0.5 to 2.9). So the page uses the robot without a price. That choice was made after seeing the result.
- **Rechecked** with the browser version, which is written separately and has its own crowds (`scripts/crossing_browser_check.js`). On 803 crossings: 12% for "keeps walking", 7% with reactions and 7% with the price. It also counts who the robot itself makes slow down or turn, leaving out ripples through the crowd. That was about 12 people a crossing for all three, so expecting reactions did not win by barging through.

"People moved" compares each person with the same crowd replayed without a robot, so it includes ripples from person to person.

All of this is in simulation, so it says nothing about whether a robot is safe around real people.

## Next

- [x] The crossing, the robots and the first check
- [x] A page where you pick the start, the goal and how busy it is, and can switch reactions on and off
- [x] Make a price for pushing people about, so that the robot does not win by bullying
- [x] A final test with its rule fixed first, on crossings nobody has used (seeds from 6,000,000)
