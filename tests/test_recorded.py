import numpy as np
import pytest
import torch

from whatif.data import robot_stops, to_person_frame
from whatif.model import would_pass_close
from whatif.recorded import cut_scenes, helmet_offset, resample
from whatif.skeleton import FACE_OFFSET, INDEX
from whatif.toy import HISTORY, STEPS
from whatif.training import fit, scenes


def walker(frames=200, speed=1.2):
    root = np.stack([np.arange(frames) * speed * 0.1, np.zeros(frames)], -1)
    return root, np.zeros(frames), root + [2.0, 1.0]


def test_resampling_never_uses_the_future():
    times = np.arange(0, 5, 0.01)
    values = np.zeros(len(times))
    values[times > 2.0 + 1e-6] = 1.0  # something happens just after t = 2 s
    ticks, out = resample(times, values)
    assert np.allclose(np.diff(ticks), 0.1)
    assert out[20] == 0.0 and out[21] == 1.0


def test_a_gap_in_the_recording_stays_a_gap():
    times = np.concatenate([np.arange(0, 1, 0.01), np.arange(2, 3, 0.01)])
    ticks, out = resample(times, np.ones(len(times)))
    assert np.isnan(out[(ticks > 1.15) & (ticks < 1.95)]).all()
    assert np.isfinite(out[ticks < 0.95]).all()


def test_helmet_worn_at_an_angle_is_corrected():
    rng = np.random.default_rng(0)
    t = np.arange(600) * 0.1
    root = np.stack([5 * np.cos(t * 0.25), 5 * np.sin(t * 0.25)], -1)  # 1.25 m/s in a circle
    looking = np.arctan2(np.gradient(root[:, 1]), np.gradient(root[:, 0])) + rng.normal(0, .2, 600)
    assert helmet_offset(looking + 2.0, root) == pytest.approx(2.0, abs=0.06)
    with pytest.raises(ValueError, match="walking"):
        helmet_offset(looking, np.zeros((600, 2)))


def test_cut_scenes_skips_missing_data_and_distant_robots():
    root, yaw, robot = walker()
    all_starts = cut_scenes(root, yaw, robot)[3]
    assert len(all_starts) == (200 - STEPS) // 5 + 1
    root[100] = np.nan
    starts = cut_scenes(root, yaw, robot)[3]
    assert not any(s <= 100 < s + STEPS for s in starts) and len(starts) > 0
    assert len(cut_scenes(*walker()[:2], robot + 50)[3]) == 0


def test_face_point_shows_head_direction():
    root, yaw, robot = walker()
    _, body, _, _ = cut_scenes(root, yaw + np.pi / 2, robot)
    assert np.allclose(body[..., INDEX["face"], :2], [0, FACE_OFFSET])


def test_recorded_scenes_go_all_the_way_through_training():
    root, yaw, robot = walker()
    data = to_person_frame(*cut_scenes(root, yaw, robot)[:3])
    model = fit(data, "head", steps=5, batch_size=8, log=None)
    assert torch.isfinite(model.imagine(data, 2)[0]).all()


def test_training_can_continue_from_an_earlier_model():
    root, yaw, robot = walker()
    data = to_person_frame(*cut_scenes(root, yaw, robot)[:3])
    first = fit(data, "head", steps=5, batch_size=8, log=None)
    before = first.person_in[0].weight.detach().clone()
    second = fit(data, "head", steps=5, batch_size=8, log=None, model=first)
    assert second is first and not torch.equal(before, second.person_in[0].weight)


def test_robot_stops():
    batch = scenes(0, 4)[0][0]
    halted = robot_stops(batch)
    assert torch.equal(halted.robot[:, :HISTORY], batch.robot[:, :HISTORY])
    assert halted.robot[:, HISTORY - 1:].diff(dim=1).abs().max() == 0
    assert batch.robot[:, HISTORY - 1:].diff(dim=1).abs().max() > 0  # original untouched


def test_a_close_encounter_uses_the_plan_and_the_past_but_not_what_the_person_did_next():
    root, yaw, _ = walker(STEPS)  # walks along +x at 1.2 m/s
    crossing = np.stack([np.full(STEPS, root[25, 0]), (np.arange(STEPS) - 25) * 0.1], -1)
    far = crossing + [0, 4.0]
    dodged = root.copy()
    dodged[HISTORY:, 1] += 0.1 * np.arange(1, 31)  # really moved aside, which must not change the answer
    scene = [cut_scenes(r, yaw, o)[:3] for r, o in ((root, crossing), (dodged, crossing), (root, far))]
    data = to_person_frame(*(np.concatenate(x) for x in zip(*scene)))
    assert would_pass_close(data, 1.5).tolist() == [True, True, False]
