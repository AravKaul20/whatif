import numpy as np
import pytest

from whatif.thor_magni import Run, read_run, run_to_scenes, yaw_from_matrix


def spin(yaw):
    """A turn about the vertical, stored column by column as in the real files."""
    c, s, z = np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)
    return np.stack([c, s, z, -s, c, z, z, z, z + 1], -1)


def fake_run(seconds=30):
    t = np.arange(0, seconds, 0.01)
    a = np.stack([1.2 * t, 0 * t], -1)
    b = np.stack([1.2 * t, 0 * t + 2], -1)
    return Run(times=t, people={"p1": (a, 0 * t + 0.7), "p2": (b, 0 * t)},
               robot=a + [2.0, -1.0], day="d1", scenario="3")


@pytest.fixture
def csv_file(tmp_path):
    """Ten made-up rows under a shortened copy of a real header."""
    def columns(body):
        return [f"{body} - 1 X", *(f"{body} Centroid_{a}" for a in "XYZ"), *(f"{body} R{i}" for i in range(9))]

    head = ["Frame", "Time", *columns("DARKO_Robot"), *columns("Helmet_6"), "Helmet_6 TB3_G2D_X", *columns("LO1")]
    turn = [f"{x:.6f}" for x in spin(np.array(0.5))]
    rows = [[str(i), f"{i / 100:.2f}", "1", "3000", "-1000", "300", *turn,
             "1", str(1000 + 10 * i), "2000", "1700", *turn, "0.5", "1", "9", "9", "9", *turn] for i in range(1, 11)]
    rows[4][16:29] = ["N/A"] * 13              # helmet lost: position and rotation
    rows[5][3:6] = [""] * 3                    # robot lost, written the other way
    rows.insert(8, rows[7])                    # two real files repeat a row
    top = [["FILE_ID", "120522_SC3A_R1"], ["N_FRAMES_QTM", "10"],
           ["CONTIGUOUS_ROTATION_MATRIX", "\"[['R0', 'R3', 'R6'], ['R1', 'R4', 'R7'], ['R2', 'R5', 'R8']]\""],
           ["BODY_NAMES", "Helmet_6", "LO1", "DARKO_Robot", ""],
           ["BODY_ROLES", "Visitors-Group 2", "Carried", "Differential-Teleoperated", ""]]
    path = tmp_path / "THOR-Magni_120522_SC3A_R1.csv"
    path.write_text("\n".join(",".join(r) for r in top + [head] + rows), encoding="utf-8")
    return path


def test_reading_a_file(csv_file):
    run = read_run(csv_file)
    assert (run.name, run.day, run.scenario) == ("120522_SC3A_R1", "120522", "3")
    assert run.roles["Helmet_6"] == "Visitors-Group 2"
    assert set(run.people) == {"Helmet_6"}  # LO1 is a carried object, not a person
    root, yaw = run.people["Helmet_6"]
    assert np.allclose(run.times, np.arange(1, 11) / 100)  # the repeated row is gone
    assert root[0] == pytest.approx([1.01, 2.0]) and run.robot[0] == pytest.approx([3.0, -1.0])
    assert yaw[0] == pytest.approx(0.5, abs=1e-5)


def test_missing_values_stay_missing(csv_file):
    run = read_run(csv_file)
    root, yaw = run.people["Helmet_6"]
    assert np.flatnonzero(np.isnan(root[:, 0])).tolist() == [4] and np.isnan(yaw[4])
    assert np.flatnonzero(np.isnan(run.robot[:, 0])).tolist() == [5]


def test_yaw_from_matrix():
    yaw = np.linspace(-3, 3, 50)
    assert np.allclose(yaw_from_matrix(spin(yaw)), yaw)


def test_scenes_have_the_agreed_shape():
    s = run_to_scenes(fake_run())
    n = len(s["root"])
    assert n > 50 and s["root"].shape == (n, 40, 2) and s["body"].shape == (n, 40, 23, 3)
    assert s["is_robot"].all() and set(s["day"]) == {"d1"}
    assert set(s["scenario"]) == {"3"} and len(s["scenario"]) == n


def test_helmet_angle_is_removed():
    s = run_to_scenes(fake_run())
    face = s["body"][..., 22, :2]
    assert np.allclose(np.arctan2(face[..., 1], face[..., 0]), 0, atol=0.05)


def test_other_people_can_stand_in_for_the_robot():
    s = run_to_scenes(fake_run(), stand_ins=True)
    assert (~s["is_robot"]).any() and s["is_robot"].any()


@pytest.mark.parametrize("a, b, together", [
    ("Visitors-Group 2", "Visitors-Group 2", True),
    ("Carrier- Large Object Leader", "Carrier- Large Object Follower", True),
    ("Visitors-Group 2", "Visitors-Group 3", False),
    ("Visitors-Alone", "Visitors-Alone", False),
    ("Carrier-Box", "Carrier-Bucket", False)])
def test_people_walking_together_never_stand_in_for_each_other(a, b, together):
    run = fake_run()
    run.roles = {"p1": a, "p2": b}
    assert (~run_to_scenes(run, stand_ins=True)["is_robot"]).any() != together
