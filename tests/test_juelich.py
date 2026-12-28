import zipfile

import numpy as np

from whatif.juelich import how_busy, read_run, to_frames


def test_both_days_are_read_in_the_same_units(tmp_path):
    with zipfile.ZipFile(tmp_path / "z.zip", "w") as z:
        z.writestr("crossing_90_a_09.txt", "1 0 200 200 170\n1 25 300 200 170\n")
        z.writestr("crossing_90_d_3.txt", "# x\n1 0 0 1 1.7\n1 16 1 1 1.7\n")
    for run in ("a_09", "d_3"):
        t, p = read_run(tmp_path / "z.zip", run)[1]
        assert np.allclose(t, [0, 1]) and np.allclose(p, [[0, 0], [1, 0]])


def test_frames_use_nobody_twice_and_split_at_jumps():
    t = np.arange(0, 2, 0.04)
    walk = np.stack([t, 0 * t], 1)
    jump = walk + np.where(t[:, None] > 1, [0, 3], [0, 0])
    frames = to_frames({5: (t, walk), 9: (t + 1, jump)})
    assert len(frames) == 30 and [len(f) for f in frames[:9]] == [1] * 9
    assert np.allclose(frames[5][0], [0, 0.5, 0])
    assert {p[0] for f in frames for p in f} == {0, 1, 2}  # the jump made a third person
    assert all(len({p[0] for p in f}) == len(f) for f in frames)


def test_how_busy_counts_only_the_floor():
    busy = how_busy([[], [[0, 0, 0], [1, 5, 0], [2, 4, 4], [3, 9, 0]]], (-6, 6, -6, 6))
    assert np.allclose(busy, [0, 2 / 80], atol=1e-3)


def test_the_last_frame_survives_rounding():
    for n in range(2, 200):
        t = 0.1 * 7 + np.arange(n) * 0.1  # (end - start) / 0.1 often lands just under a whole number
        assert sum(map(len, to_frames({1: (t, np.zeros((n, 2)))}))) == n
