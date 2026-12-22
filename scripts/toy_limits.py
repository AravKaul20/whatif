"""The best reaction score anyone could get in the toy world.

A perfect predictor still cannot know which way someone dodges when it is a tie,
or how they will wobble. So the top score is below 1. This replays the true
rules many times with those unknowns redrawn, and averages.

    python scripts/toy_limits.py
"""
import argparse
import json

import numpy as np

from whatif.toy import HISTORY, robot_approach, robot_plan, sample_people, simulate


def limits(n=1000, repeats=40, seed=123):
    rng = np.random.default_rng(seed)
    people = sample_people(rng, n)
    approach, heading, speed = robot_approach(rng, people)
    robots = [np.concatenate([approach, robot_plan(rng, people, approach[:, -1], heading, speed)], 1)
              for _ in range(2)]

    def change(who):
        a, b = (simulate(who, r)[0][:, HISTORY:] for r in robots)
        return b - a

    truth = change(people)

    def score(knows_attention):
        redraw, total = np.random.default_rng(seed + 1), np.zeros_like(truth)
        for _ in range(repeats):
            other = sample_people(redraw, n)
            other.speed, other.phase = people.speed, people.phase
            other.wander[:, :HISTORY] = people.wander[:, :HISTORY]
            if knows_attention:
                other.attentive = people.attentive
            total += change(other) / repeats
        return float(1 - ((total - truth) ** 2).sum() / (truth ** 2).sum())

    return {"knows who noticed the robot": score(True), "has to guess who noticed": score(False)}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    print(json.dumps(limits(), indent=2))
