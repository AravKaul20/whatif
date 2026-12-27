# Stage 2: The Robot Plans. Implementation Plan

**Goal:** find out whether a planner that imagines people with our model does better than one that assumes everyone keeps walking.

**Architecture:** `street.py` is a second made-up world whose people follow different rules from `toy.py`. `planner.py` tries many robot paths (CEM), asks an "imaginer" what people would do for each, and picks the best. Every planner in a comparison shares everything except the imaginer.

## Global constraints

- Follow every rule in `CLAUDE.md`, above all "do not grade the planner inside the world its model was trained on". The model learns from `toy.py` only. It never sees `street.py`, not even to choose settings.
- Compare plans using the same z.
- Seeds: below 500,000 for tests, 500,000 to 999,999 for trying things out, from 1,000,000 for the gate. The gate's streets are used once.
- A win here shows the planner works. It says nothing about safety around real people.

### Task 1: The second simulator

- [x] `src/whatif/street.py`: several people with goals, who avoid each other and notice the robot at different moments. Half step aside, 30% stop and wait, 20% carry on.
- [x] Tests: replays are exact, nobody reacts to what the robot has not done yet, only people who noticed react, people move at human speeds, and the model can read a street.

### Task 2: The planner, and whether it could win at all

- [x] `src/whatif/planner.py`, with tests that the robot cannot jump and that people and robot are compared at the same moment.
- [x] `scripts/planner_ceiling.py`: planners that look inside the simulator, to show the best any model could do. Results in `docs/EXPERIMENTS.md`.

### Task 3: Our model as an imaginer

- [x] Train three seeds on the toy world with the plan, and three without it, and save them (`scripts/train_for_planner.py`, 3.3 minutes each).
- [x] Write `imagines_with(model)`: one person at a time, with the same z for every path. Test that its frames line up with the simulator's.
- [x] Check on trial streets that it runs, and how well it predicts there next to "keeps walking". Do not tune the model on this.

### Task 4: The gate

- [x] Write the rule and commit it before running.
- [x] Run "keeps walking", our model without the plan, and our model with it, on streets nobody has used.
- [x] Report collisions and time for each seed, with 95% ranges over streets.

**Result, 27 December 2026:** not passed. See [EXPERIMENTS.md](../EXPERIMENTS.md).

**Gate (from the roadmap):** fewer collisions than "keeps walking", without taking longer.

**A second question, reported beside it:** is the model with the plan better than the one without? Task 2 shows why it must be asked apart. Here, collisions fall mostly from knowing where people are going. Knowing how they react mostly saves time. So passing the gate alone would not show that reactions help.

### Task 5: Stop

- [ ] Go through the result with Arav before Stage 3.
