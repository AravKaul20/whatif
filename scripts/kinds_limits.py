"""How predictable is the world with five kinds of people, and what does believing the wrong kind cost?

    python scripts/kinds_limits.py

No model is involved: the true rules are replayed with what a predictor could not know drawn again.
"""
import copy

import numpy as np

from whatif.toy import HISTORY, KINDS, robot_approach, robot_plan, sample_people, simulate


def main(n=1500, repeats=25):
    names, rng = list(KINDS), np.random.default_rng(5)
    people = sample_people(rng, n, names)
    approach, heading, speed = robot_approach(rng, people)
    robots = [np.concatenate([approach, robot_plan(rng, people, approach[:, -1], heading, speed)], 1) for _ in range(2)]

    def change(who):
        a, b = (simulate(who, r)[0][:, HISTORY:] for r in robots)
        return b - a

    truth = change(people)

    def score(guess, who=slice(None)):
        return 1 - ((guess - truth)[who] ** 2).sum() / (truth[who] ** 2).sum()

    def average_guess(knows_who_noticed):
        redraw, total = np.random.default_rng(6), 0
        for _ in range(repeats):
            other = sample_people(redraw, n, names)
            other.speed, other.phase = people.speed, people.phase
            other.wander[:, :HISTORY] = people.wander[:, :HISTORY]
            if knows_who_noticed:
                other.attentive = people.attentive
            total = total + change(other) / repeats
        return total

    print(f"knows who noticed, but not their kind or settings  {score(average_guess(True)):+.2f}")
    print(f"has to guess that too                              {score(average_guess(False)):+.2f}")
    print("\nbelieves everyone is (row), about people who really are (column)")
    print(" " * 11 + "".join(f"{k:>12s}" for k in names))
    for i, name in enumerate(names):
        other = copy.deepcopy(people)
        other.kind = np.full(n, i)
        guess = change(other)
        print(f"{name:11s}" + "".join(f"{score(guess, people.kind == j):+12.2f}" for j in range(len(names))))


if __name__ == "__main__":
    main()
