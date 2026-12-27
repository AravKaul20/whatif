"""Do people move aside for the robot at all? A simple test, without a trained model.

Take everyone the robot is heading for. Compare where they go with where people went who
walked alike, in the same part of the room, without a robot in their way. Then count how many
ended up further to the side away from the robot. If nobody reacts, that is about half.

How far from half could be luck? To find out, give everyone the robot from another recording.
Nobody can have reacted to that one, so whatever the count shows then is luck or the room.
"""
import numpy as np

from .toy import DT, STEPS

NOW = 4            # we watch frames 0 to 4. Later, many people would already have begun to step aside
CLOSE = 1.5        # metres. The same distance as a close encounter
SOON, LATEST = 2.0, 5.0  # seconds. The robot will be close within LATEST, but not yet within SOON
CLEAR = 2.5        # metres. A robot that stays further away than this is not in the way
WALKING = 0.4      # m/s. Someone standing has no sideways
ALIKE = 20         # how many similar walkers each person is compared with
LOOK = slice(NOW + 10, NOW + 26)  # where people are 1 to 2.5 seconds later


def encounters(root, robot):
    """Who is the robot heading for? Uses only the first five frames.

    Returns who is counted, who can serve as comparison, and which way is "away" (+1 left, -1 right).
    """
    seconds = NOW * DT
    walk = (root[:, NOW] - root[:, 0]) / seconds
    gap = robot[:, NOW] - root[:, NOW]
    closing = (robot[:, NOW] - robot[:, 0]) / seconds - walk
    when = -(gap * closing).sum(-1) / ((closing ** 2).sum(-1) + 1e-6)

    def closest(within):  # where the robot will be at its closest, if both go on like this
        return gap + closing * np.clip(when, 0, within)[:, None]

    miss = closest(LATEST)
    distance = np.linalg.norm(miss, axis=-1)
    walking = np.linalg.norm(walk, axis=-1) > WALKING
    not_yet = np.linalg.norm(closest(SOON), axis=-1) >= CLOSE
    robot_left = walk[:, 0] * miss[:, 1] - walk[:, 1] * miss[:, 0] > 0
    return walking & not_yet & (distance < CLOSE), walking & (distance > CLEAR), np.where(robot_left, -1, 1)


def further_left(root, step, now, look, who, compare, run):
    """How much further left than people who walk alike does each person in `who` end up? In metres.

    step (N, 2) is how far each person moved in the last 0.4 seconds up to frame `now`.
    """
    walk = step / (NOW * DT)
    speed = np.linalg.norm(walk, axis=-1, keepdims=True)
    ahead = walk / np.maximum(speed, 1e-6)
    later = (root[:, look] - root[:, now, None]).mean(1)
    sideways = ahead[:, 0] * later[:, 1] - ahead[:, 1] * later[:, 0]  # + is left of where they were heading

    # Alike: the same place, direction and speed, but from another recording.
    walker = np.concatenate([root[:, now], ahead, speed], 1)
    a, b = walker[who], walker[compare]
    unlike = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
    unlike[run[who][:, None] == run[compare][None]] = np.inf
    alike = compare[np.argpartition(unlike, ALIKE, axis=1)[:, :ALIKE]]
    return sideways[who] - sideways[alike].mean(1)


def away_share(root, robot, run, count=None):
    """Which share of people ended up further to the side away from the robot than people who walk alike?

    Returns the share and how many people it is based on. `count` limits who is counted, but not
    who they are compared with.
    """
    who, compare, away = encounters(root, robot)
    if count is not None:
        who = who & count
    who, compare = np.flatnonzero(who), np.flatnonzero(compare)
    left = further_left(root, root[:, NOW] - root[:, 0], NOW, LOOK, who, compare, run)
    return float((away[who] * left > 0).mean()), len(who)


def shuffle_robots(robot, run, seed):
    """Give every recording the robot of another one. It keeps driving as it did, only for other people."""
    rng = np.random.default_rng(seed)
    where = [np.flatnonzero(run == r) for r in np.unique(run)]
    other = rng.permutation(len(where))
    while (other == np.arange(len(where))).any():
        other = rng.permutation(len(where))
    shuffled = robot.copy()
    for rows, k in zip(where, other):
        start = rng.integers(len(where[k]))
        shuffled[rows] = robot[where[k][(start + np.arange(len(rows))) % len(where[k])]]
    return shuffled


def robot_from_another_time(track, start, seed, least=150):
    """The same recording's robot, but at least 15 seconds earlier or later. Nobody can react to that one.

    track (T, 2) is the robot over the whole recording, start (N,) the first frame of each scene.
    Every scene shifts by the same amount, so the robot keeps driving as it did.
    Returns the robot paths and the frame each one starts at. Untracked stretches stay NaN.
    """
    length = len(track) - STEPS + 1
    lag = np.random.default_rng(seed).integers(least, length - least + 1)
    moved = (start + lag) % length
    return track[moved[:, None] + np.arange(STEPS)], moved


def not_steered(track, start, seconds=3.0, within=0.1):
    """Had the robot stood still or kept straight on at a steady speed, up to the last frame we watch? Shape (N,).

    Then the driver was not steering it around anyone during those seconds.
    """
    back = round(seconds / DT)
    frames = np.asarray(start)[:, None] + np.arange(-back, NOW + 1)
    path = track[np.maximum(frames, 0)]
    path = np.where((frames < 0)[..., None], np.nan, path)  # before the recording began: unknown, so not counted
    part = np.linspace(0, 1, path.shape[1])[None, :, None]
    straight_on = path[:, :1] + part * (path[:, -1:] - path[:, :1])
    return np.linalg.norm(path - straight_on, axis=-1).max(1) < within
