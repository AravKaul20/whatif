# Stage 1: Real People, Real Robot. Implementation Plan

> **For agentic workers:** use superpowers:executing-plans or superpowers:subagent-driven-development to work through this plan task by task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Find out whether knowing the robot's plan, and seeing head direction, improves predictions of real people near a moving robot.

**Architecture:** A loader turns THÖR-MAGNI's CSV files into one `.npz` file of 4-second scenes. The existing `scripts/train_real.py` then trains four models and compares them on recording days they never saw.

**Tech stack:** Python 3.10+, NumPy, PyTorch, pytest. No new dependencies: read the CSV files with the standard `csv` module.

## Global constraints

- Follow every rule in `CLAUDE.md`, above all "no future in the history" and "test on whole recording days".
- Never commit anything from `data/`.
- 10 frames a second, 10 frames of history, 30 of future.
- Never fill a gap using later frames.

## What already exists

| Function | In | What it does |
| --- | --- | --- |
| `resample(times, values)` | `whatif/recorded.py` | 100 to 10 frames a second, past samples only |
| `helmet_offset(sensor_yaw, root)` | `whatif/recorded.py` | Finds the angle a helmet was worn at |
| `cut_scenes(root, head_yaw, other, stride=5, max_distance=8.0)` | `whatif/recorded.py` | Returns root, body, robot, start frames |
| `check_scenes(root, body, robot)` | `whatif/data.py` | Refuses wrong shapes, missing values, wrong units |

---

### Task 0: Set up, and finish Stage 0

**Files:** Modify `docs/EXPERIMENTS.md`, `docs/ROADMAP.md`

- [ ] **Step 1:** Run `nvidia-smi`. If there is an NVIDIA GPU, install PyTorch with the command from https://pytorch.org/get-started/locally/, then run `pip install -e ".[dev]"`.
- [ ] **Step 2:** Run `pytest`. Expected: all pass.
- [ ] **Step 3:** Run `python scripts/run_toy_grid.py --seeds 3 --steps 6000 --out results/toy_long.json`. Time the first run and tell Arav how long the rest will take.
- [ ] **Step 4:** Check the Stage 0 gate: head beats dots on `reaction_score` with every seed. If it does not, stop and find out why. Nothing in Stage 1 can be trusted until it does.
- [ ] **Step 5:** Add the results to `docs/EXPERIMENTS.md`, tick the last Stage 0 box, and commit: `results: finish stage 0`

### Task 1: Look at the files before writing any code

**Files:** Modify `docs/DATA.md`

- [ ] **Step 1:** Download `THOR_MAGNI.zip` (1.1 GB) from https://zenodo.org/records/10407223 and unpack it into `data/thor_magni/`.
- [ ] **Step 2:** Confirm git ignores it. Run `git status`. Expected: nothing under `data/` is listed.
- [ ] **Step 3:** Open one Scenario 3 file by hand and record the following in `docs/DATA.md`, under a new heading "THÖR-MAGNI file format":
  - how many header lines come before the column names
  - the names of the time, person position, person rotation and robot position columns
  - the units: millimetres or metres
  - how a missing value is written
  - how a person's ID, the day and the scenario appear in the file name or header
- [ ] **Step 4:** Count how many minutes have a moving robot and at least one person within 8 metres. Record the number. If it is under 20 minutes, tell Arav before going on, and do Task 4 before Task 3.
- [ ] **Step 5:** Check whether the same person ID appears on more than one day. If so, split by person instead of by day, and add a row to `docs/DECISIONS.md`.
- [ ] **Step 6:** Commit: `docs: record the THÖR-MAGNI file format`

### Task 2: The loader

**Files:** Create `src/whatif/thor_magni.py`, `scripts/make_thor_scenes.py`, `tests/test_thor_magni.py`

**Interfaces**

- Consumes: the four functions above, and the column names from Task 1.
- Produces:
  - `read_run(path) -> Run`, where `Run` is a dataclass with `times (T,)`, `people: dict[str, (root (T, 2), yaw (T,))]`, `robot (T, 2)`, `day: str`, `scenario: str`. Metres and radians. NaN for missing.
  - `yaw_from_matrix(m) -> (T,)`, for `m` of shape `(T, 9)`.
  - `run_to_scenes(run, stand_ins=False) -> dict` with the six arrays described in `docs/DATA.md`.

- [ ] **Step 1: Write the failing tests.** Build the test file's CSV from the real header found in Task 1, with 10 made-up rows.

```python
import numpy as np
from whatif.thor_magni import Run, run_to_scenes, yaw_from_matrix


def spin(yaw):
    c, s, z = np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)
    return np.stack([c, -s, z, s, c, z, z, z, z + 1], -1)


def fake_run(seconds=30):
    t = np.arange(0, seconds, 0.01)
    a = np.stack([1.2 * t, 0 * t], -1)
    b = np.stack([1.2 * t, 0 * t + 2], -1)
    return Run(times=t, people={"p1": (a, 0 * t + 0.7), "p2": (b, 0 * t)},
               robot=a + [2.0, -1.0], day="d1", scenario="3")


def test_yaw_from_matrix():
    yaw = np.linspace(-3, 3, 50)
    assert np.allclose(yaw_from_matrix(spin(yaw)), yaw)


def test_scenes_have_the_agreed_shape():
    s = run_to_scenes(fake_run())
    n = len(s["root"])
    assert n > 50 and s["root"].shape == (n, 40, 2) and s["body"].shape == (n, 40, 23, 3)
    assert s["is_robot"].all() and set(s["day"]) == {"d1"}


def test_helmet_angle_is_removed():
    s = run_to_scenes(fake_run())
    face = s["body"][..., 22, :2]
    assert np.allclose(np.arctan2(face[..., 1], face[..., 0]), 0, atol=0.05)


def test_other_people_can_stand_in_for_the_robot():
    s = run_to_scenes(fake_run(), stand_ins=True)
    assert (~s["is_robot"]).any() and s["is_robot"].any()
```

- [ ] **Step 2:** Run `pytest tests/test_thor_magni.py`. Expected: fails, because `whatif.thor_magni` does not exist.
- [ ] **Step 3: Write the loader.** `read_run` depends on Task 1. The rest is:

```python
"""Read THÖR-MAGNI recordings. The file format is described in docs/DATA.md."""
from dataclasses import dataclass

import numpy as np

from .recorded import cut_scenes, helmet_offset, resample


@dataclass
class Run:
    times: np.ndarray
    people: dict
    robot: np.ndarray
    day: str
    scenario: str
    name: str = "run"


def yaw_from_matrix(m):
    """Heading of the sensor's x axis. m holds R row by row: R[0,0] R[0,1] R[0,2] R[1,0] ..."""
    return np.arctan2(m[:, 3], m[:, 0])


def run_to_scenes(run, stand_ins=False):
    robot = resample(run.times, run.robot)[1]
    tracks = {}
    for who, (root, yaw) in run.people.items():
        root = resample(run.times, root)[1]
        # Resample the angle as a direction, so 179 and -179 degrees stay neighbours.
        direction = resample(run.times, np.stack([np.cos(yaw), np.sin(yaw)], -1))[1]
        yaw = np.arctan2(direction[:, 1], direction[:, 0])
        try:
            tracks[who] = root, yaw - helmet_offset(yaw, root)
        except ValueError:
            continue  # this person hardly walked, so their helmet angle is unknown
    parts = []
    for who, (root, yaw) in tracks.items():
        others = [(robot, True)]
        if stand_ins:
            others += [(r, False) for o, (r, _) in tracks.items() if o != who]
        for other, is_robot in others:
            r, b, o, _ = cut_scenes(root, yaw, other)
            parts.append((r, b, o, np.full(len(r), is_robot)))
    if not parts:
        raise ValueError(f"{run.name}: nobody walked enough to use")
    root, body, other, is_robot = (np.concatenate(x) for x in zip(*parts))
    return dict(root=root, body=body, robot=other, is_robot=is_robot,
                day=np.full(len(root), run.day), run=np.full(len(root), run.name))
```

- [ ] **Step 4:** The rotation matrix may be stored by column instead of by row. Check one person on real data: after `helmet_offset`, their yaw should mostly match their walking direction. If it runs backwards when they turn, use `np.arctan2(m[:, 1], m[:, 0])` and update the test's `spin` to match.
- [ ] **Step 5:** Run `pytest`. Expected: all pass.
- [ ] **Step 6:** Write `scripts/make_thor_scenes.py`. It reads every Scenario 3 and 4 file, calls `run_to_scenes`, joins the results, calls `check_scenes`, and saves `data/thor_magni.npz`. Print the number of scenes per day and per scenario. Give it a `--stand-ins` flag, which also adds Scenarios 1 and 2.
- [ ] **Step 7: Look at it.** Draw 12 random scenes from above: the person's path, the direction of the face at each frame, and the robot's path. Check that faces point roughly along the path and that nobody jumps. Show Arav.
- [ ] **Step 8:** Commit: `feat: load THÖR-MAGNI`

### Task 3: The comparison

**Files:** Modify `docs/EXPERIMENTS.md`

- [ ] **Step 1:** Run `python scripts/train_real.py --scenes data/thor_magni.npz`.
- [ ] **Step 2:** Repeat with `--seed 1 --out results/real_seed1.json` and `--seed 2 --out results/real_seed2.json`.
- [ ] **Step 3:** Read the placebo lines before the headline:
  - "plan gain, robot never in view" should be close to 0.
  - `change_if_robot_stops_far_m` should be much smaller than `change_if_robot_stops_near_m`.
- [ ] **Step 4:** Check for memorising. If the score on training scenes is much lower than on the test day, the model is learning the recordings by heart. Halve `--steps` for every model and run again. Choose the number of steps on one day only, and leave that day out of the final results.
- [ ] **Step 5:** Fill in the Stage 1 tables in `docs/EXPERIMENTS.md`, whatever the results are.
- [ ] **Step 6:** Commit: `results: stage 1 comparison`

### Task 4: More data from people around people

Do this if Task 1 found under 20 minutes of robot data, or if a 95% range in Task 3 includes zero.

**Files:** Modify `src/whatif/training.py`, `scripts/train_real.py`, `tests/test_recorded.py`

**Interfaces**

- Produces: `fit(..., model=None)`. When a model is given, training continues from it.

- [ ] **Step 1: Write the failing test.**

```python
def test_training_can_continue_from_an_earlier_model():
    root, yaw, robot = walker()
    data = to_person_frame(*cut_scenes(root, yaw, robot)[:3])
    first = fit(data, "head", steps=5, batch_size=8, log=None)
    before = first.person_in[0].weight.detach().clone()
    second = fit(data, "head", steps=5, batch_size=8, log=None, model=first)
    assert second is first and not torch.equal(before, second.person_in[0].weight)
```

- [ ] **Step 2:** Run it. Expected: `TypeError: fit() got an unexpected keyword argument 'model'`.
- [ ] **Step 3:** In `fit`, add the argument `model=None`. Replace the two lines that create the model with:

```python
    if model is None:
        model = ReactionModel(inputs, use_plan).to(device)
        model.learn_scale(data.body)
```

- [ ] **Step 4:** In `train_real.py`, add `--pretrain`. When it is set, call `fit` on the training rows where `is_robot` is False, then `fit` again with `model=` on the rows where it is True, at a tenth of the learning rate. Never pretrain on rows from the test day.
- [ ] **Step 5:** Build the scenes again with `--stand-ins`, repeat Task 3 with `--pretrain`, and record both sets of results.
- [ ] **Step 6:** Commit: `feat: pretrain on people around people`

### Task 5: The gate

- [ ] **Step 1:** Compare the results with the Stage 1 gate in `docs/ROADMAP.md`.
- [ ] **Step 2:** Write three sentences in `docs/EXPERIMENTS.md`: what H1 looks like now, what H2 looks like now, and the strongest reason to doubt both.
- [ ] **Step 3:** Stop and go through it with Arav before starting Stage 2.
