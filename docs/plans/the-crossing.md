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

## Cutting the bumps that were left

**How do they happen?** 1,100 practice crossings with the page's robot, 85 with a bump, looking at the first bump in each:

- 84% were with someone who never makes way or had not noticed the robot.
- In 65%, that person had turned by more than 20 degrees in the last second. People turn to avoid *each other*, and the robot thought they would walk straight on.
- The robot saw it too late. Of the plans made 0.6 to 0.9 seconds before, only 7% expected a bump. Of those made 0.3 to 0.6 seconds before, 49% did. The robot only made a new plan every 0.3 seconds.

**Seven ideas.** Six on their own, on 1,000 practice crossings with 100 people, against the robot as it was (6.1% with a bump). Ranges are 95%:

| Idea | Hit someone | Change in bumps, points | Change in time, s |
| --- | --- | --- | --- |
| Also plan for people who do not react at all | 5.3% | −0.8 (−2.5 to 0.9) | 0.66 (0.54 to 0.78) |
| **Expect people to make way for each other** | 4.6% | −1.5 (−3.1 to 0.1) | 0.09 (−0.01 to 0.18) |
| Guess where people want to go from the last 1.5 seconds | 6.9% | 0.8 (−1.1 to 2.7) | 0.26 (0.15 to 0.37) |
| Watch who makes way | 6.7% | 0.6 (−1.2 to 2.4) | 0.44 (0.34 to 0.55) |
| Keep 15 cm more distance | 9.6% | 3.5 (1.5 to 5.6) | 1.31 (1.17 to 1.46) |
| **Make a new plan every 0.1 seconds** | 4.6% | −1.5 (−3.1 to 0.1) | −0.25 (−0.33 to −0.16) |

Then combinations, on 1,000 other practice crossings (robot as it was: 7.2%):

| Combination | Hit someone | Change in bumps, points | Change in time, s |
| --- | --- | --- | --- |
| Both ideas in bold | 2.8% | −4.4 (−6.1 to −2.7) | −0.34 (−0.43 to −0.25) |
| Both, and people dodge each other twice as strongly | 2.0% | −5.2 (−7.0 to −3.5) | −0.29 (−0.38 to −0.20) |
| **Both, and a bump far ahead counts for up to 70% less** | 1.8% | −5.4 (−7.1 to −3.8) | −0.39 (−0.48 to −0.30) |
| Both, and people make less way for the robot | 2.2% | −5.0 (−6.7 to −3.3) | 0.14 (0.04 to 0.24) |

The third one is the new robot. Its 1.8% is probably flattering, because it is the best of several: on 1,000 more practice crossings it was 3.3%, against 5.3% for the same robot without reactions.

The rule for how people avoid each other is the robot's own look-ahead rule again. In the crowd itself, people are pushed apart by how close they are now.

### The final test of the fixes

*Written before running it.* 2,000 crossings nobody has used (from 3,000,000), 100 people, once, with the page's own code: `scripts/crossing_fixes_test.js`, graded by `scripts/grade_crossing_fixes.py`.

Two questions, each answered yes only if the new robot hits someone in fewer crossings, with the whole 95% range of the difference below zero, and is not clearly slower (the range of the difference in time does not lie wholly above zero):

1. **Do the fixes help?** The new robot against the robot that was on the page.
2. **Does expecting reactions still help?** The new robot against the same robot expecting nobody to react to it.

Reported beside them, and unable to change the answers: how many people made way, and 600 crossings with 140 people (from 3,100,000).

**Result, 28 December 2026: the fixes help. Expecting reactions no longer clearly prevents bumps at this crowd size, but it still saves time.**

| People | Robot | Hit someone | Time | People who made way |
| --- | --- | --- | --- | --- |
| 100 | Old robot | 6.9% | 9.77 s | 11.9 |
| 100 | **New robot** | **3.1%** | **9.53 s** | **11.6** |
| 100 | New robot, no reactions | 3.9% | 10.08 s | 12.0 |
| 140 | Old robot | 15.3% | 10.67 s | 17.9 |
| 140 | **New robot** | **5.3%** | **10.14 s** | **17.2** |
| 140 | New robot, no reactions | 8.8% | 10.98 s | 17.7 |

The new robot against the others, with 95% ranges. *p* is how often luck alone would split the crossings where only one of the two hit someone at least this unevenly:

| People | Against | Change in bumps, points | *p* | Change in time, s |
| --- | --- | --- | --- | --- |
| 100 | Old robot | −3.8 (−5.0 to −2.6) | under 0.0001 | −0.24 (−0.30 to −0.18) |
| 100 | No reactions | −0.8 (−1.8 to 0.2) | 0.14 | −0.55 (−0.62 to −0.49) |
| 140 | Old robot | −10.0 (−13.2 to −7.0) | under 0.0001 | −0.52 (−0.67 to −0.38) |
| 140 | No reactions | −3.5 (−6.2 to −1.0) | 0.011 | −0.84 (−0.99 to −0.68) |

1. **Do the fixes help? Yes.** Bumps more than halved, and it is faster too.
2. **Does expecting reactions still help? By the rule, no.** The range for bumps with 100 people includes zero. The time saved is clear. With 140 people both are clear, but that comparison was beside the rule, not part of it.

So a good part of what expecting reactions did for the old robot is now done by planning more often and expecting people to avoid each other. The ranges were recalculated separately and agree.

The fixes were found and tested in the same simulated crowd, so they may be partly fitted to how it moves. There is still room to improve: the robot that knew everything hit someone in 0.6% of 160 practice crossings, though in the Python version of the crossing, with the old settings.

## Crowds that move by other rules

The fixes were found and tested in one crowd. The models in chapters 1 to 3 looked good until people followed other rules, so the same question goes to this robot. `demo/crowds.js` has three other crowds:

| Crowd | What is different |
| --- | --- |
| **Timers** | People care about how *soon* they would collide, not how close they are (the force from Karamouzas, Skinner and Guy, 2014) |
| **Seekers** | People look along 15 directions, pick the clearest one towards where they are going, and slow down when it is blocked. Nothing pushes them at a distance (after Moussaïd, Helbing and Theraulaz, 2011) |
| **Wild** | They move like the usual crowd, but a third come in groups, people stop dead for 1 to 3 seconds, some turn left or right half way, and 15% come over to look at the robot |

In all three, as before, half of the people make way for the robot, 30% stop and wait, 20% never make way, and it takes them a moment to notice it.

**Checked without the robot only.** With 100 people the crowds have 33 to 41 people inside the crossing (the usual one: 38), walk at 74% to 99% of the speed they want (88%), and rarely overlap. Nothing about the robot was changed or tried in them before the rule below was written.

### The test

*Written before running it.* 1,000 crossings in each crowd, 100 people, from 5,000,000 (Timers), 5,100,000 (Seekers) and 5,200,000 (Wild), once, with `scripts/crossing_fixes_test.js` and `scripts/grade_crossing_fixes.py`. The robot is exactly the one on the page.

1. **Do the fixes hold up?** Yes, if in *all three* crowds the new robot hits someone in fewer crossings than the old one, with the whole 95% range of the difference below zero, and is not clearly slower.
2. **Does expecting reactions help?** The same rule against the new robot with no reactions, answered for each crowd by itself.

What I expect: the fixes hold up with Timers and Wild. Seekers may be the exception, because they walk straighter, so there is less for the robot to gain from expecting people to make way for each other. Wild should have the most bumps.

**Result, 28 December 2026: not passed. The fixes clearly helped in two of the three crowds, and the rule asked for all three.**

| Crowd | Old robot | New robot | New robot, no reactions |
| --- | --- | --- | --- |
| Timers | 2.6%, 9.68 s | **1.7%, 9.43 s** | 2.5%, 10.38 s |
| Seekers | 4.1%, 9.70 s | **2.5%, 9.50 s** | 4.7%, 10.16 s |
| Wild | 12.5%, 10.22 s | **6.3%, 9.93 s** | 6.6%, 10.69 s |

The new robot against the others, with 95% ranges:

| Crowd | Against | Change in bumps, points | *p* | Change in time, s | By the rule |
| --- | --- | --- | --- | --- | --- |
| Timers | Old robot | −0.9 (−2.1 to 0.3) | 0.20 | −0.25 (−0.34 to −0.15) | **No** |
| Seekers | Old robot | −1.6 (−3.1 to −0.1) | 0.044 | −0.21 (−0.29 to −0.12) | Yes, only just |
| Wild | Old robot | −6.2 (−8.3 to −4.1) | under 0.0001 | −0.29 (−0.40 to −0.19) | Yes |
| Timers | No reactions | −0.8 (−2.0 to 0.4) | 0.26 | −0.95 (−1.07 to −0.82) | No |
| Seekers | No reactions | −2.2 (−3.8 to −0.7) | 0.008 | −0.67 (−0.77 to −0.56) | Yes |
| Wild | No reactions | −0.3 (−2.2 to 1.6) | 0.83 | −0.75 (−0.88 to −0.63) | No |

- **It did not fall apart, as the trained models did.** In every crowd the new robot had the fewest bumps of the three and was clearly the fastest.
- **Why Timers failed the rule:** there was little left to fix. Those people avoid collisions early, and even the old robot hit someone in only 2.6% of crossings. 1,000 crossings are too few to tell a small gain from luck. More were not added afterwards, because adding until it passes would make the rule worthless.
- **Expecting reactions saves time in every crowd,** 0.7 to 0.95 seconds. It clearly prevents bumps only among the Seekers.
- **The unpredictable crowd is the hard one:** 6.3%, twice the 3.1% of the usual crowd. Which of its habits causes that was not tested.
- **The guess beforehand was half wrong.** It expected Timers to pass and Seekers to be the exception. It was the other way round. Wild did have the most bumps.

The ranges were recalculated separately and agree. All four crowds are simulated, and all of them share how people notice the robot and how many make way.

## Among recorded people

Every crowd so far was simulated, by rules written for this project. Here the robot meets real walking: [recordings from Jülich](../DATA.md#recordings-for-the-crossing) of hundreds of people walking through a crossing of two 4 m wide corridors.

**Recorded people never see the robot,** so nobody makes way and nobody stops for it. That alone makes it hard. In our *own* simulated crowd, recorded and played back so that it cannot react either, the robot hit someone in 21%, 38% and 73% of practice trips at the three crowd sizes, instead of about 3% at rush hour. So the share of trips with a bump says little about real walking. Two things give it meaning: comparing robots on the same trips, and how close the people come to each other.

**Practice** was on two runs with a pillar in the middle (`c_01`, `c_02`), which the test leaves out. The people there came within 0.5 m of each other on 70% of their walks, so what the simulation calls a bump is ordinary closeness. They came within 0.3 m on 9%.

### The test

*Written before running it.* All runs without a pillar or a roundabout sign that have at least 10 starting moments: `a_01`, `a_09`, `a_10`, `d_1`, `d_2`, `d_3` and `d_5`. A starting moment comes every 2 s, if the next 12 s have between 0.15 and 0.6 people per square metre of floor. The page's three crowds have 0.19, 0.32 and 0.49. On the first day (`a`) the robot goes both ways through the corridor the camera saw. On the second (`d`) it starts from each of the four sides. That gives 357 moments and 1,148 trips, once, with `scripts/crossing_real_test.js` and `scripts/grade_crossing_real.py`. The only thing added to the robot is that driving into a wall costs as much as a bump.

1. **Does it read real people better if it expects them to avoid each other?** This is the first of the three fixes, tested by itself and without a robot in the picture. Yes, if its guess of where people will be 1.5 seconds later is closer than "they walk straight on", with the whole 95% range of the difference below zero.
2. **Does the page's robot hit fewer people than the first version?** Yes, if it does so in fewer trips, with the whole range below zero, and is not clearly slower. A hit is coming within 0.5 m of someone while driving towards them at more than 0.2 m/s. Being walked into does not count, but is reported.

Ranges come from redrawing whole blocks of 20 seconds, because moments close together are alike. Beside the rules: other distances and times, the robots that expect no reactions, and our own crowd played back in the same way.

What I expect: **no to the first question.** In practice the new guess was 3 cm *worse* at 1.5 seconds (2.6 to 4.0). For the second, practice showed no clear difference.

**Result, 28 December 2026: no to the first question, yes to the second.**

**1. The rule for how people avoid each other is wrong about real people.** 29,235 guesses, average distance from where the person really was:

| Seconds ahead | "They walk straight on" | "They avoid each other" | Difference, cm |
| --- | --- | --- | --- |
| 0.5 | 0.112 m | 0.120 m | 0.9 (0.7 to 1.0) |
| 1 | 0.204 m | 0.225 m | 2.1 (1.7 to 2.4) |
| **1.5** | **0.320 m** | **0.345 m** | **2.5 (2.0 to 3.0)** |
| 2 | 0.452 m | 0.478 m | 2.6 (2.0 to 3.1) |
| 3 | 0.724 m | 0.753 m | 2.9 (2.1 to 3.7) |

It was worse in all seven runs. In our own crowd, played back the same way, the same rule makes the guess 3.0 cm *better* at 1.5 seconds (2.7 to 3.3). So this fix had learned how our simulated people walk, not how people walk.

**2. The page's robot still hits fewer people than the first version.** 1,148 trips:

| Robot | Hit someone | Within 0.5 m | Within 0.3 m | Time |
| --- | --- | --- | --- | --- |
| First version | 61.1% | 78.7% | 58.6% | 10.36 s |
| **Page robot** | **56.3%** | 74.6% | 55.8% | 10.25 s |
| First version, no reactions | 60.4% | 76.3% | 61.8% | 9.85 s |
| Page robot, no reactions | 53.2% | 71.4% | 54.4% | 10.83 s |
| The same, and people do not avoid each other | 52.0% | 70.7% | 54.1% | 10.59 s |
| *The real people, among themselves (3,292 walks)* | | *74%* | *15%* | |

Against the first version: −4.9 points (−7.7 to −2.0) and −0.11 s (−0.25 to 0.04). In our own crowd played back: 45.5% against 53.4%, −8.0 points (−13.6 to −2.7).

- **The gain is unlikely to come from the avoiding rule.** Leaving it out changes hits by −1.2 points, which could be luck (−3.8 to 1.1). That leaves planning more often and worrying less about far-off bumps, which were not tested apart here.
- **Expecting reactions neither clearly helps nor clearly hurts** when nobody can react: 3.0 points more hits (−0.6 to 6.5), but 0.58 s faster (0.36 to 0.82).
- **This is still a lot of bumps.** The robot came within 0.3 m of someone on 56% of its trips. The real people did that to each other on 15% of their walks. They can see each other, and nobody saw the robot. Nothing here says how often it would happen if people could see it.

**A flaw.** Hitting a wall cost only as much as a bump, so a surrounded robot sometimes drove into one: 2.5% of trips for the page's robot, 3.5% for the first version, and up to 16% for the others. The answer to the second question stays the same without those trips (−5.8 points, −8.8 to −2.8) and with a wall counted as a hit (−5.2, −8.1 to −2.4). This check was added after seeing the result.

## A rule learned from real people

The avoiding rule was wrong about real people, so this looks for a better one in the seven runs already used above. About 190 variants were tried.

- **Most of the error was not about avoiding.** People sway as they walk. The robot measured their direction over 0.3 seconds, so it took sway for a change of direction. Measuring over a full second cuts the miss at 1.5 seconds from 31.9 to 27.7 cm.
- **People take on the pace of those ahead who walk the same way.** Adding that brings it to 26.1 cm.
- **Avoiding adds next to nothing on top.** The old rule misses by 34.5 cm.

The new rule is those two things and no avoiding: `look: 10, follow: .4, dodge: 0`.

**It does not suit the simulated crowds.** In 150 practice crossings each, the robot with the new rule hit someone in 15.3% of the unpredictable crowd against 4.7% now, 4.7% against 1.3% among careful people, and about the same in the other two. Simulated people do not sway, and some stop dead, which a one-second look notices late. Using the short look when someone suddenly changes closed only part of the gap in the guesses. So whatever the test says, **the page keeps its present robot**, because the page's people are simulated.

### The test

*Written before running it.* The runs nobody has used, chosen by the same rule as before (at least 10 starting moments between 0.15 and 0.6 people per square metre): `b_02`, `b_03`, `b_07`, `e_1`, `e_2`, `e_3` and `e_4`, 345 moments. They differ from the runs the rule was learned from in one way: people were shown a roundabout sign. Run once, with `scripts/crossing_real_test.js <recordings> <result> rule` and `scripts/grade_walking_rule.py`. All ranges redraw blocks of 20 seconds.

1. **Is the new rule closer than "they walk straight on"?** Yes, if its miss 1.5 seconds ahead is smaller, with the whole 95% range below zero.
2. **Does following add anything to the longer look?** The same, against walking straight on with the direction measured over a full second.
3. **Does the robot hit fewer people with the new rule than with the page's?** Yes, if it does so in fewer trips, with the whole range below zero, and is not clearly slower.

What I expect: yes to the first and a narrow yes to the second. The third could go either way. In 122 practice trips it was 54.9% against 59.0%, but 0.3 s slower.

**Result, 28 December 2026: yes to all three, the third only just.** 25,239 guesses. Average miss in cm:

| Seconds ahead | The page's avoiding rule | Straight on | Straight on, longer look | **New rule** |
| --- | --- | --- | --- | --- |
| 0.5 | 12.8 | 11.3 | 10.5 | **10.3** |
| 1 | 25.6 | 22.0 | 20.2 | **19.5** |
| **1.5** | 39.5 | 34.6 | 32.7 | **31.6** |
| 2 | 55.4 | 49.9 | 46.5 | **44.9** |
| 3 | 88.4 | 81.5 | 75.4 | **74.1** |

1. **Closer than straight on: yes.** −3.1 cm at 1.5 seconds (−4.1 to −2.1). By run it helped in all four `e` runs (−3.6 to −5.3) and in `b_02` (−1.1), but not in the two busier `b` runs (+0.6 and +1.0).
2. **Following adds to the longer look: yes.** −1.2 cm (−1.6 to −0.7). At 3 seconds it could be luck (−3.3 to 0.9).
3. **Fewer hits: yes, only just.** 1,054 trips:

| Robot | Hit someone | Within 0.3 m | Time | In a wall |
| --- | --- | --- | --- | --- |
| Page robot | 53.4% | 48.9% | 10.36 s | 3.0% |
| **New rule** | **50.5%** | 45.6% | 10.17 s | 3.8% |
| Longer look only | 52.2% | 46.4% | 10.16 s | 3.1% |
| New rule, no reactions | 46.2% | 44.7% | 11.08 s | 10.0% |

New rule against the page robot: −2.9 points (−5.9 to −0.1). A simpler count of the trips where only one of the two hit someone gives 104 against 135, p = 0.052, so treat this one as a hint.

Expecting reactions *costs* hits here: 4.3 points more (0.8 to 7.6), though the robot is 0.92 s faster and goes into a wall less often. Recorded people cannot react, so a robot that counts on it is wrong every time.

**The page keeps its present robot,** as decided before the test.

## A crowd that walks like the recorded people

The rule learned from real people did badly in the simulated crowds, because those crowds do not walk like real people. Measured in the same way, at rush hour:

| | Recorded, 4 runs | The usual crowd | **Lifelike** | Recorded, 4 other runs |
| --- | --- | --- | --- | --- |
| Sway, cm | 2.5 | 2.3 | **2.4** | 2.6 |
| Turn in 1 s, half / top 10% / top 2% of the time, degrees | 5 / 15 / 26 | 11 / 35 / 60 | **5 / 15 / 27** | 6 / 19 / 32 |
| Change of speed in 1 s, the same, m/s | 0.11 / 0.30 / 0.48 | 0.13 / 0.43 / 0.65 | **0.10 / 0.37 / 0.55** | 0.10 / 0.29 / 0.46 |
| Typical speed, m/s | 1.13 | 0.99 | **1.06** | 0.93 |
| Extra distance, worst 10% | 2.3% | 12% | **3.0%** | 5.8% |
| Closest neighbour, closest 5% / typical, m | 0.41 / 0.71 | 0.44 / 0.89 | **0.38 / 0.80** | 0.37 / 0.64 |
| Miss at 1.5 s: straight on / longer look / new rule / avoiding, cm | 35 / 33 / 32 / 38 | 48 / 53 / 52 / 44 | **35 / 36 / 36 / 38** | 37 / 36 / 35 / 42 |

The usual crowd's "sway" is slow swerving, about 0.35 times a second. Recorded people sway 0.9 times a second, once every two steps.

`Lifelike` in `demo/crowds.js` is a new model, not the usual crowd with sway added. People keep the speed that the gap in front allows, after [Tordeux, Chraibi and Seyfried (2016)](https://doi.org/10.1007/978-3-319-33482-0_29), lean a little away from others, and sway. Twelve numbers were tuned to `a_09`, `a_10`, `d_2` and `d_3`, about 1,050 tries. **The check was on `b_03`, `b_07`, `e_2` and `e_3`, which it was not tuned to.** Its distance from them, over all 18 measures with 0 as a perfect match, is 0.56. The usual crowd is at 2.66, the careful one at 1.56, the gap finders at 16.6 and the unpredictable one at 7.2. The four recordings it was tuned to are themselves at 0.89.

Two things are not from the recordings. **How people react to the robot** is still my own rule, since nobody recorded met one. And these people walk apart from each other more evenly than real ones, who bunch up.

### The test

*Written before running it.* 2,000 rush-hour crossings from 8,000,000, once, with `scripts/crossing_fixes_test.js 8000000 2000 100 <result> Lifelike rule`. Beside the rules, 800 packed ones from 8,100,000. Each question gets a yes if the first robot bumps into someone in fewer crossings, with the whole 95% range below zero, and is not clearly slower.

1. **Does the page's robot still beat the first version?**
2. **Is the rule learned from real people better than the page's?** Only if yes does the page's robot change.
3. **Does expecting reactions help?** With the new rule, against the same robot that expects none.

What I expect, after 360 practice crossings (first version 2.8%, the page's robot 2.2%, new rule 3.3%, new rule without reactions 1.4%): all three could well be no, because bumps are rare here for every robot.

**Result, 28 December 2026: yes, no, no. The page's robot stays as it is.**

| Robot | Rush hour (2,000): bumped someone | Time | Packed (800): bumped someone | Time |
| --- | --- | --- | --- | --- |
| First version | 3.4% | 9.53 s | 7.6% | 10.14 s |
| **Page's robot** | **2.1%** | **9.27 s** | **3.4%** | **9.83 s** |
| New rule | 2.7% | 9.32 s | 5.2% | 9.78 s |
| Longer look only | 2.6% | 9.32 s | 4.8% | 9.76 s |
| New rule, no reactions | 3.2% | 9.77 s | 6.6% | 10.51 s |

1. **The page's robot beats the first version: yes.** −1.2 points (−2.15 to −0.20) and 0.26 s faster. Packed: −4.3 points (−6.3 to −2.3).
2. **The rule learned from real people is better: no.** 0.55 points *more* (−0.35 to 1.45), which could be luck. Packed, 1.9 points more (0.1 to 3.8).
3. **Expecting reactions prevents bumps: no.** −0.55 points (−1.50 to 0.40), which could be luck. It saves 0.45 s (0.39 to 0.51). This was asked of the new rule. The page's own robot without reactions was not run in this crowd.

**A rule that predicts people better did not drive better.** One possible reason, not tested: a small average miss is not what matters. Bumps come from the few people who suddenly slow or turn, and a one-second look notices them late. The avoiding rule is wrong on average, but it may keep the robot careful where people are about to meet.

## Next

- [x] The crossing, the robots and the first check
- [x] A page where you pick the start, the goal and how busy it is, and can switch reactions on and off
- [x] Make a price for pushing people about, so that the robot does not win by bullying
- [x] A final test with its rule fixed first, on crossings nobody has used (seeds from 6,000,000)
- [x] Find out how the remaining bumps happen, and cut them (final test from 3,000,000 and 3,100,000)
- [x] Test it in three crowds that move by other rules (from 5,000,000, 5,100,000 and 5,200,000)
- [x] Test it among recorded people
- [x] Learn a rule for how people walk from the recordings, and test it on unused runs
- [x] Make the simulated people walk more like the recorded ones, and test the new rule there (from 8,000,000 and 8,100,000)
