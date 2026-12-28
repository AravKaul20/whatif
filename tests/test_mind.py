"""The browser's copy of the model must give the same answers as the real one."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from whatif.data import Batch, person_turn, to_person_frame
from whatif.model import ReactionModel
from whatif.planner import Score, cost, roll
from whatif.skeleton import INDEX
from whatif.toy import HISTORY, make_days, make_scenes

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from export_minds import export  # noqa: E402

RUN = """
import {readFileSync} from 'node:fs'; import {pathToFileURL} from 'node:url';
const [mind, folder] = process.argv.slice(2), M = await import(pathToFileURL(mind));
const q = JSON.parse(readFileSync(folder + '/ask.json')), info = JSON.parse(readFileSync(folder + '/minds.json'));
const read = n => { const b = readFileSync(folder + '/' + n + '.bin'); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length) };
const out = {paths: {}};
for (const n in info) { const m = new M.Mind(info[n], read(n));
  out.paths[n] = q.scenes.map(s => { m.watch(s.person, s.head, s.robot, s.meetings); return m.imagine(s.plans, Float32Array.from(s.dice)) }) }
out.roll = M.roll(q.start, q.actions); out.cost = q.scenes.map(s => M.cost(s.plans[0], [s.plans[1]], q.goal));
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_the_browser_model_matches(tmp_path):
    torch.manual_seed(0)
    n, s = 6, make_scenes(4, 6, plans=2)
    models = {}
    for name, use_plan, remembers in (("plan", True, False), ("blind", False, False), ("memory", True, True)):
        m = ReactionModel("head", use_plan, remembers=remembers)
        with torch.no_grad():  # untrained models say almost nothing, so shake every weight
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        m.learn_scale(torch.as_tensor(s["body"][0]))
        models[name] = m.eval()
    # turn and move every scene, so that the change of viewpoint is tested too
    turn = np.array([[np.cos(2.0), -np.sin(2.0)], [np.sin(2.0), np.cos(2.0)]])
    spin = lambda x: x @ turn.T
    root, robot = [spin(s[k]) + [3.0, -1.0] for k in ("root", "robot")]
    body = s["body"].astype(float).copy()
    body[..., :2] = spin(body[..., :2])
    z = torch.randn(n, 16)
    head, face = body[0, :, :HISTORY, INDEX["head"]], body[0, :, :HISTORY, INDEX["face"]]
    yaw = np.arctan2(*(face - head)[..., :2].transpose(2, 0, 1)[::-1])
    def as_page(root, body, robot, i, frames):
        head, face = body[i, :frames, INDEX["head"]], body[i, :frames, INDEX["face"]]
        yaw = np.arctan2(*(face - head)[:, 1::-1].T)
        return {"person": root[i, :frames].tolist(), "head": np.concatenate([head, yaw[:, None]], -1).tolist(), "robot": robot[i, :frames].tolist()}
    days = [(spin(r) + 1.0, np.concatenate([spin(b[..., :2]), b[..., 2:]], -1), spin(p) + 1.0) for r, b, p in make_days(6, n, 3)]
    known = [i % 4 for i in range(n)]  # how many earlier meetings each person has had
    start, goal = dict(x=.3, y=-.2, yaw=.4, speed=.5), [8.0, 0.0]
    actions = np.random.default_rng(0).uniform([0, -1.5], [1.2, 1.5], (6, 2))
    ask = {"start": start, "goal": goal, "actions": actions.tolist(), "scenes": [
        {"person": root[0, i, :HISTORY].tolist(), "head": np.concatenate([head[i], yaw[i, :, None]], -1).tolist(),
         "robot": robot[0, i, :HISTORY].tolist(), "plans": robot[:, i, HISTORY:].tolist(), "dice": z[i].tolist(),
         "meetings": [as_page(*d, i, 40) for d in days[:known[i]]]} for i in range(n)]}
    export(models, tmp_path)
    (tmp_path / "ask.json").write_text(json.dumps(ask))
    (tmp_path / "run.mjs").write_text(RUN)
    (tmp_path / "mind.mjs").write_bytes((ROOT / "demo" / "mind.js").read_bytes())  # so that node reads it as a module
    got = json.loads(subprocess.run(["node", str(tmp_path / "run.mjs"), str(tmp_path / "mind.mjs"), str(tmp_path)],
                                    capture_output=True, text=True, check=True).stdout)
    for name, m in models.items():
        for k in range(2):
            now, back = person_turn(root[0], robot[0])
            path = np.concatenate([robot[0][:, :HISTORY], robot[k][:, HISTORY:]], 1)
            with torch.no_grad():
                past = [to_person_frame(r, b.astype(np.float32), p) for r, b, p in days]
                past = Batch(*(torch.stack([getattr(d, x) for d in past], 1) for x in ("root", "body", "robot")))
                met = torch.arange(3)[None] < torch.tensor(known)[:, None]
                scene = to_person_frame(root[0], body[0].astype(np.float32), path)
                want = m(scene, z, *((past, met) if m.remembers else ()))[0].numpy()
            want = np.einsum("nji,ntj->nti", back, want) + now[:, None]
            assert np.abs(np.array(got["paths"][name])[:, k] - want).max() < 2e-3
    path, yaws, speeds = roll(np.array([start["x"], start["y"]]), np.array(start["yaw"]), np.array(start["speed"]), actions)
    assert np.allclose(np.array(got["roll"]), np.concatenate([path, yaws[:, None], speeds[:, None]], 1))
    ours = cost(robot[0][:, None, HISTORY:], robot[1][None, :, None, HISTORY:, None], np.tile(goal, (n, 1)), Score())[:, 0]
    assert np.allclose(got["cost"], ours)


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
@pytest.mark.parametrize("page", ["index.html", "you.html"])
def test_the_page_script_has_no_typos(page, tmp_path):
    script = (ROOT / "demo" / page).read_text(encoding="utf-8").split("<script", 1)[1].split(">", 1)[1].split("</script>")[0]
    (tmp_path / "page.mjs").write_text(script, encoding="utf-8")
    done = subprocess.run(["node", "--check", str(tmp_path / "page.mjs")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
