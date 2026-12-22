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
- **Markers drop out.** Missing values are marked "N/A" or left empty. Treat them as gaps. Never fill them in using later frames.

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

Forty frames at 10 a second: one second of history, three of future.
