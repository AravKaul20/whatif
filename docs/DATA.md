# Data

Checked on 22 December 2026. "Not confirmed" means I could not find it stated.

## What to use, and when

| Dataset | Stage | People | Robot | Head | Full body | Access | Licence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [THÖR-MAGNI](https://zenodo.org/records/10407223) | 1 | 40, about 3.5 hours | Moves in Scenarios 3 to 5 | ✅ | ❌ | Open, 1.1 GB | CC BY 4.0 |
| [HARPER](https://intelligolabs.github.io/HARPER) | 3 | 17, 607 sequences | Spot, joints tracked | Not confirmed | ✅ 21 joints | Linked from the project page | Dataset licence not confirmed |
| [InterHuman](https://github.com/tr3e/InterGen) | 3 | Pairs of people | None | ✅ from joint rotations | ✅ 22 joints | Google Drive link | CC BY-NC-SA 4.0, no sharing copies |
| [JRDB](https://jrdb.erc.monash.edu/dataset/) | 4 | Crowds, 54 sequences | Often standing still | In 3D pose version | In 3D pose version | 3D pose download not confirmed | CC BY-NC-SA 3.0 |

"NC" licences do not allow commercial use. If this might become a company, get proper legal advice before training anything you plan to sell on InterHuman or JRDB.

## THÖR-MAGNI

**Why it comes first:** it is the only one here with a robot driving among people, precise head direction, open access, and a licence that allows any use with credit.

**What is recorded:** position and head orientation from a tracked helmet at 100 frames a second. Head orientation is a 9-number rotation matrix. 16 of the 40 people also wore eye trackers.

| Scenario | Robot | Use |
| --- | --- | --- |
| 1 and 2 | Standing still | Pretraining only |
| 3 | Moving, driven by a person with a remote control | Main training and testing |
| 4 | Drives itself to goals set by hand, with a supervisor who can stop it | Testing. Recorded on one day |
| 5 | Helps a worker move storage bins | Leave out at first. The person is working with the robot, not walking past it |

**Problems to handle**

- **The driver could see everyone.** This is H3. The placebo checks exist because of it.
- **There is not much robot data.** All five scenarios add up to 52 runs of four minutes. The part where a robot drives among people is smaller.
- **Helmets sit at odd angles.** `helmet_offset` in `src/whatif/recorded.py` corrects this for each person and run.
- **In Scenario 4 most people were told to follow the robot** (28 of the 36 person-runs). People with the role "Visitors-Alone HRI" walk up to the robot, and it leads them to their next goal ([paper](https://arxiv.org/abs/2403.09285), section 4.3.4). For them the robot's plan gives away where they are going, which is not a reaction. Look at Scenario 3 on its own before believing a gain from the plan.
- **Markers drop out.** Missing values are marked "N/A" or left empty. Treat them as gaps. Never fill them in using later frames.

### People standing in for the robot

`scripts/make_thor_scenes.py --stand-ins --out data/thor_magni_people.npz` pairs every person with every other person, in Scenarios 1 to 4. It is used only for pretraining. It holds the same 20,213 robot scenes as `data/thor_magni.npz`, plus 83,212 scenes of people around people.

| | Robot scenes used for grading | People scenes |
| --- | --- | --- |
| Someone passes within 1 m in the next 3 seconds | 394 | 6,018 |
| Within 2 m | 3,286 | 25,374 |

**Companions are left out.** The header gives each person's role, such as "Visitors-Group 2" or "Carrier- Large Object Leader". Pairs in the same group, or carrying the same object, walk the same way 85% of the time when they are within 3 m. For other pairs it is 16%. Companions would teach the model to follow. That removes 20,696 scenes.

### THÖR-MAGNI file format

Checked on 22 December 2026 by reading all 24 files of Scenarios 3 and 4, and the body names and roles of the other 28.

| What | How it is stored |
| --- | --- |
| File name | `THOR-Magni_120522_SC3A_R1.csv`: day (12 May 2022), scenario 3, condition A, run 1 |
| Header | 16 lines of facts about the recording. Line 17 holds the column names, and the data starts on line 18 |
| Time | `Time`, in seconds, 100 rows a second |
| Person's position | `Helmet_6 Centroid_X` and `Helmet_6 Centroid_Y`, in **millimetres** |
| Person's head rotation | `Helmet_6 R0` to `Helmet_6 R8` |
| Robot's position | `DARKO_Robot Centroid_X` and `DARKO_Robot Centroid_Y`, in millimetres |
| Missing value | `N/A`. The dataset's guide says it can also be an empty cell |
| Roles | Header lines `BODY_NAMES` and `BODY_ROLES`, in the same order |
| Not a person | `LO1`, a large object that two people carry |

**The rotation is stored by column.** The header says so: `[['R0', 'R3', 'R6'], ['R1', 'R4', 'R7'], ['R2', 'R5', 'R8']]`. So the heading is `arctan2(R1, R0)`. The data agrees. While people walk, the head is typically 11° from the walking direction when read by column, and 34° when read by row (156 person-runs).

**How much there is.** "Moving" means faster than 0.1 m/s.

| Day | Scenario | Recorded | Robot moving, someone within 8 m | Added up over people |
| --- | --- | --- | --- | --- |
| 120522 | 3 | 16.3 min | 8.7 min | 38.8 min |
| 130522 | 3 | 16.2 min | 11.6 min | 43.2 min |
| 170522 | 3 | 16.0 min | 11.4 min | 38.4 min |
| 180522 | 3 | 15.9 min | 12.3 min | 41.8 min |
| 300922 | 4 | 32.6 min | 13.1 min | 49.4 min |
| **All** | | 97.0 min | **57.2 min** | 211.5 min |

**After cutting into scenes** (`scripts/make_thor_scenes.py`): 20,213 scenes of 4 seconds, 12,257 of them with a robot that moves more than 0.5 m.

| | Scenario 3 | Scenario 4 |
| --- | --- | --- |
| Scenes with a moving robot | 8,146 | 4,111 |
| Robot never in the person's view (placebo) | 1,236 | 615 |
| Robot nearer than 3 m | 2,677 | 1,961 |
| Robot further than 6 m | 952 | 555 |
| Person walking the same way as the robot, within 3 m | 10% | 26% |

Neighbouring scenes start half a second apart, so they overlap heavily. These are far fewer independent moments than the numbers suggest.

**Oddities**

- **People are often untracked:** about 44% of the time in Scenario 3 and 12% in Scenario 4. Most of that is in gaps longer than a second, so those stretches give no scenes.
- **The robot is untracked** for about a third of `120522_SC3B_R2`, `300922_SC4B_R3` and `300922_SC4B_R4`.
- **The robot is parked** for all of `120522_SC3B_R2`, although the header calls it teleoperated.
- **Two files repeat two rows each:** `130522_SC3B_R2` and `170522_SC3A_R2`. The repeats are exact copies, so the loader drops them.
- **There are no person IDs.** `Helmet_6` is a helmet, and it is reused every day. See `docs/DECISIONS.md`.

## HARPER

17 people each did 15 actions with Spot, captured by a 6-camera motion capture system in a 6 × 6 metre area. Ten of the 15 actions involve touching the robot, so choose which ones to use with care.

## InterHuman

Two-person motion such as hugging, boxing and dancing. It teaches how bodies move together. It does not teach how people walk around each other.

## JRDB and JRDB-Pose3D

The original first choice for crowds, now moved to Stage 4 for three reasons:

- The robot [is often stationary](https://arxiv.org/html/2602.09076), so there is little to react to.
- The [3D poses](https://arxiv.org/abs/2602.03064) were smoothed using the frames before and after. A little of the future is mixed into each frame, which could make bodies look better at predicting than they are.
- The dataset page does not mention the 3D version yet.

## The shape every dataset must take

A loader's job is to write one `.npz` file with these arrays. Everything after that already works.

| Name | Shape | Meaning |
| --- | --- | --- |
| `root` | (N, 40, 2) | Person's floor position, metres |
| `body` | (N, 40, 23, 3) | Body points relative to that position. Unknown points are 0 |
| `robot` | (N, 40, 2) | Robot's floor position, metres |
| `day` | (N,) | Recording day. We test on whole days |
| `run` | (N,) | Which recording it came from |
| `is_robot` | (N,) | True for the real robot, False for a person standing in |
| `scenario` | (N,) | Optional. Which part of the dataset it came from, so each can be graded on its own |

Forty frames at 10 a second: one second of history, three of future.

## Other recordings for H1

Looked up on 27 December 2026, from each project's own page, repository or paper. Only PeRoI has been downloaded, see the end of this section. THÖR-MAGNI shows that people make room for the robot but not that they respond when it changes course. To settle H1 we want a faster robot, close encounters, and above all a robot whose moves were **not** chosen by someone, or something, watching the people.

| Dataset | Robot and who steers it | People | Size | Licence | Main problem |
|---|---|---|---|---|---|
| [PeRoI](https://zenodo.org/records/18876411) ([paper](https://arxiv.org/abs/2503.16481)) | Unitree Go1, driven along a **path fixed in advance**. Also three standing robots, and no robot at all | 18,669 walks on two outdoor sites, about 16% of them with an interaction | 109 MB | CC BY 4.0 | No head direction. How often the moving robot turns, its speed and the number of walks near it are not stated |
| [Zucker](https://github.com/AlexanderDavid/ZuckerDataset) ([paper](https://arxiv.org/abs/2307.08668)) | TurtleBot 2, up to 0.5 m/s, under three programs. One **drives straight and ignores people**. The same scenes also without a robot | 6 people, 309 walks, 97 robot drives, 25 minutes | 18 MB | None given | Very small. The two programs that turn do so because of the people. Positions were smoothed, possibly with future samples |
| [PAMELA](https://github.com/akaimody123/PAMELA_dataset) | A wheelchair at low and at high speed, a slow Pepper robot, and people only. Steering not stated | 20 short runs | 2 MB | None given | Hardly documented |
| [CrowdBot v2](https://zenodo.org/records/17730584) | Qolo, a vehicle that shares control with its rider | Street markets, about 200 minutes | Many parts, mostly 25 to 40 GB each | CC BY 4.0 | The rider sees everyone. People are tracked from the robot itself |
| [SiT](https://spalaboratory.github.io/SiT) | Husky, remotely driven | Crowds, indoors and out | Not checked | CC BY-NC-ND 4.0 | The driver sees everyone |
| [Walkers and a crossing robot](https://arxiv.org/abs/1609.07955) (Vassallo and others) | Set on a full, partial or no collision course | Lab study with motion capture | | | We found no public data |

**None fits perfectly.** We found no open recordings where the robot turns at random moments, which would be the cleanest test.

**PeRoI, checked after downloading (27 December 2026): too little for H1.** We counted moments and never looked at how people responded, so nothing about the answer is known from it.

- **Hardly any moving robot.** The files hold 18,532 walks, but the moving robot is in one 24-minute recording with 226 of them. The other 2,845 walks with a robot are around standing ones. Together that is the 3,071 the paper reports, so there is no larger part to ask for, although the README calls it a "Dataset Sample".
- **It mostly drives straight.** It goes back and forth along two lines at about 0.9 m/s, close to the fixed path the paper describes.
- **Most of its "turns" are tracking error.** The course-change count finds 135 moments near 51 people. On a smoother path 106 are left, and in only 37 of those, near 23 people, does the robot's heading really change by more than 15 degrees. They come from about 20 separate turns.
- **The robot's position is rough.** It comes from a camera, stands still for a few frames and then jumps. In 4% of 0.1-second steps it moves more than 0.5 m, which is faster than 5 m/s.
- **The first count would be thin too:** the robot is heading for someone in 61 moments, near 39 people.

It could still serve to study how people walk around a standing robot, or walk with none, but that is not H1.

**Zucker is not worth trying for H1 either.** It has six people, and the two programs that turn do so because of the people. The program that ignores them never turns. So it cannot show a response to a turn that was not itself a response.

**So no open recordings we found can settle H1.** That would take new ones, where the robot turns at moments chosen at random and people are tracked precisely.

## Recordings for the crossing

Checked on 28 December 2026. The question is whether the robot in [the crossing](plans/the-crossing.md) copes with how real people walk. For a fair test the recording has to be about as busy as the simulated crossing, which has about 38 people in 12 × 12 m at rush hour.

**The recordings we already have are too empty.** Only positions were counted, and no robot was run in them.

| Recording | How busy |
| --- | --- |
| THÖR-MAGNI, all 52 runs | 2 to 4 people walking at a time, in rooms of about 16 × 7 m or 11 × 7 m |
| PeRoI without a robot, 27 recordings | Usually no more than 1 person in the busiest 12 × 12 m, and never more than 14 |

A robot would get through those without trying, so passing would prove nothing.

**The best match we found is [a crossing experiment from Jülich](https://ped.fz-juelich.de/da/2013crossing90)** (Forschungszentrum Jülich, BaSiGo project, 2013, [10.34735/ped.2013.4](https://doi.org/10.34735/ped.2013.4)). Downloaded on 28 December 2026 to `data/juelich/` (`2013crossing_90_trajectories_txt.zip`, SHA-256 starts `64c14b11`).

- 319 people on one day and 603 on another walk into a real crossing with 4 m wide arms. In most runs they come from all four sides.
- There are 46 runs. The doors are from 0.6 to 4 m wide, so some are calm, and two were stopped because it got too dense. Seven runs without a pillar or sign have at least 10 moments as busy as the page's crowds: `a_01`, `a_09`, `a_10`, `d_1`, `d_2`, `d_3` and `d_5`.
- Positions 16 or 25 times a second. The text version is one file of 86 MB. The archive's pages are under CC BY 4.0, and nothing on the page gives the data other terms.
- Some runs have a pillar in the middle or show a roundabout sign. Those are left out of the test.
- `src/whatif/juelich.py` reads it. Columns: person, frame, x, y, height. Runs `a` to `c` are in centimetres at 25 frames a second with the middle at (200, 200). Runs `d` to `g` are in metres at 16 frames a second with the middle at (0, 1).
- Some runs have jumps where the camera mixed people up. After a jump the reader starts a new person.

Two others: [crossing flows recorded in Rennes](https://zenodo.org/records/5718430) (CC BY 4.0, 244 MB) have only two groups crossing, and the UCY students' recording is about as busy but gives positions only 2.5 times a second, and we found no licence for it.

**A limit of any recording:** the people cannot see the robot, so they never make way and will walk into it if it stops. It can test how the robot reads real walking, not how people react to it.
