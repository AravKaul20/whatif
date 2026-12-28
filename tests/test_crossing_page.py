"""The browser's crossing must follow the same rules as the Python one."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from whatif.crossing import expects_reactions, make_crossing
from whatif.planner import Score, cost, keeps_walking
from whatif.toy import DT, FUTURE

DEMO = Path(__file__).parents[1] / "demo"
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs node")


def node(tmp_path, script, ask=None):
    for name in ("mind.js", "crossing.js", "crowds.js"):
        (tmp_path / name).write_bytes((DEMO / name).read_bytes())
    (tmp_path / "package.json").write_text('{"type":"module"}')
    (tmp_path / "ask.json").write_text(json.dumps(ask))
    (tmp_path / "run.js").write_text("import * as C from './crossing.js'; import * as K from './crowds.js'; import { readFileSync } from 'node:fs';\n"
                                     "const q = JSON.parse(readFileSync('ask.json'));\n" + script)
    done = subprocess.run(["node", "run.js"], capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_the_crowd_follows_the_same_rules(tmp_path):
    crowd, rng, ask, want = make_crossing(0, 1, 100), np.random.default_rng(0), [], []
    robot, vel = np.array([[0.0, -2.0]]), np.array([[0.3, 0.9]])
    for t in range(80):
        if t % 8 == 0:  # from here, the browser takes one step by itself
            c = {k: getattr(crowd, k)[0] for k in ("pos", "vel", "goal", "speed", "kind", "patience", "shown", "push", "body_yaw", "head_yaw")}
            people = [dict(id=i, ax=0, ay=0, x=c["pos"][i, 0], y=c["pos"][i, 1], vx=c["vel"][i, 0], vy=c["vel"][i, 1], gx=c["goal"][i, 0], gy=c["goal"][i, 1],
                           speed=c["speed"][i], kind=int(c["kind"][i]), patience=c["patience"][i], shown=c["shown"][i], push=c["push"][i], body=c["body_yaw"][i],
                           head=c["head_yaw"][i], wander=crowd.wander[0, i, t], glance=crowd.glance[0, i, t], looks=bool(crowd.looks[0, i, t]), clock=0) for i in range(100)]
            ask.append(dict(people=people, bot=dict(x=robot[0, 0], y=robot[0, 1], vx=vel[0, 0], vy=vel[0, 1])))
        crowd.step(robot, vel)
        if t % 8 == 0:
            want.append(np.concatenate([crowd.pos[0], crowd.vel[0], crowd.shown[0][:, None], crowd.head_yaw[0][:, None]], -1))
        robot = robot + vel * DT
        vel = np.clip(vel + rng.normal(0, 0.2, 2), -1, 1)
    got = node(tmp_path, """
        console.log(JSON.stringify(q.map(({ people, bot }) => { const c = Object.assign(Object.create(C.Crowd.prototype), { dice: new C.Dice(1), busy: 0, count: 0, people });
          c.step(bot); return c.people.map(p => [p.x, p.y, p.vx, p.vy, p.shown, p.head]) })));""", ask)
    assert np.abs(np.array(got) - np.array(want)).max() < 1e-3


def test_the_robot_imagines_and_scores_in_the_same_way(tmp_path):
    rng = np.random.default_rng(1)
    v = rng.normal(0, 1, (1, 12, 2))
    now = rng.uniform(-3, 3, (1, 12, 2))
    people = np.stack([now - v * DT * k for k in range(9, -1, -1)], 1)
    robot = np.zeros((1, 10, 2))
    paths = np.cumsum(rng.uniform(-0.12, 0.12, (1, 6, FUTURE, 2)), 2)
    paths[0, 0] = np.linspace([0, 0], [3, 0], FUTURE)  # this one arrives
    goal, score = np.array([[3.0, 0]]), Score(push=0.7)
    alone, reacts = keeps_walking(None, people, robot, None)(paths), expects_reactions(watch=False)(None, people, robot)(paths)
    ask = dict(near=[dict(x=a[0], y=a[1], vx=b[0], vy=b[1]) for a, b in zip(now[0], v[0])], paths=paths[0].tolist(), goal=goal[0].tolist())
    got = node(tmp_path, """
        const run = (w, push) => q.paths.map(p => { const f = C.imagine(p, q.near, [0, 0], w); return [f.map(k => k.map(o => [...o])), C.price(p, f, q.near, q.goal, push)] });
        console.log(JSON.stringify([run([0], 0), run([.2, .5, .8], .7)]));""", ask)
    for mine, theirs, s in ((alone, got[0], Score()), (reacts, got[1], score)):
        assert np.allclose(cost(paths, mine, goal, s, alone)[0], [p for _, p in theirs])
        theirs = np.array([f for f, _ in theirs]).reshape(6, len(mine), 12, FUTURE, 2)
        assert np.allclose(mine[:, 0].transpose(1, 0, 3, 2, 4), theirs)


def test_it_expects_people_to_make_way_for_each_other(tmp_path):
    ask = [dict(x=-1.5, y=0.1, vx=1, vy=0), dict(x=1.5, y=-0.1, vx=-1, vy=0), dict(x=0, y=9, vx=1, vy=0)]
    straight, dodging, near, far = node(tmp_path, """
        const go = d => C.onTheirOwn(q, d).map(o => [...o]), path = k => [...Array(30)].map((_, t) => t < k ? [5, 5] : [0, 0]), hit = [new Float64Array(60)];
        const cost = k => C.price(path(k), [hit], q, [0, 5], 0, .7) - C.price(path(k), [], q, [0, 5]);
        console.log(JSON.stringify([go(0), go(3), cost(1), cost(29)]));""", ask)
    straight, dodging = (np.array(x).reshape(3, FUTURE, 2) for x in (straight, dodging))
    gap = lambda x: np.linalg.norm(x[0] - x[1], axis=-1).min()  # noqa: E731
    assert np.allclose(straight[:, -1], [[1.5, 0.1], [-1.5, -0.1], [3, 9]])
    assert gap(straight) < 0.25 and gap(dodging) > 0.4
    assert np.allclose(dodging[2], straight[2])  # nobody near, so no change
    assert 9 < near and 3 < far < 4  # a bump far ahead counts for less


def test_the_same_crowd_can_be_played_again(tmp_path):
    a, b, c, busy = node(tmp_path, """
        const w = new C.World(3, 100), go = (w, wills) => { w = w.copy(); w.send(0, 6); while (w.goal) w.step({ wills, tries: 12, rounds: 1 }); return [w.trip.path, w.trip.made.size, w.crowd.people.map(p => p.x)] };
        const busy = []; for (let s = 0; s < 12; s++) { const v = new C.World(50 + s, 100); for (let i = 0; i < 200; i++) { v.step({}); busy.push(v.crowd.people.filter(p => Math.abs(p.x) < 6 && Math.abs(p.y) < 6).length) } }
        console.log(JSON.stringify([go(w, [.2, .5, .8]), go(w, [.2, .5, .8]), go(w, [0]), busy.reduce((a, b) => a + b) / busy.length]));""")
    assert a == b != c
    assert np.linalg.norm(np.array(a[0][-1]) - [0, 6]) < 0.5 and np.abs(np.diff(a[0], axis=0)).max() < 0.121
    crowd, seen = make_crossing(9, 20, 100), []
    for t in range(200):
        seen.append((np.abs(crowd.pos) < 6).all(-1).sum(-1).mean())
        crowd.step(np.full((20, 2), 1e3), np.zeros((20, 2)))
    assert abs(np.mean(seen[60:]) - busy) < 5  # as busy as the crossing the robot was tested on


def test_following_only_copies_people_ahead_who_walk_the_same_way(tmp_path):
    """A slow walker ahead slows you down. Someone behind you, or coming towards you, or far off, does not."""
    ends = node(tmp_path, """
        const me = { x: 0, y: 0, vx: 1.4, vy: 0 }, end = o => C.onTheirOwn([me, o], 0, .4)[0].slice(-2);
        console.log(JSON.stringify([[1, .3, .7, 0], [-1, .3, .7, 0], [1, .3, -1.4, 0], [5, .3, .7, 0]].map(([x, y, vx, vy]) => [...end({ x, y, vx, vy })])));""", None)
    slower, *others = np.array(ends)
    assert slower[0] < 3.7 and np.allclose(others, [[4.2, 0]] * 3)


def test_speed_is_measured_over_the_time_asked_for(tmp_path):
    """Someone who sways: a longer look sees where they are really going. Newcomers get as long as they have been in view."""
    long, short, new = node(tmp_path, """
        const w = new C.World(1, 0); let t = 0; w.crowd.step = () => { t++; w.crowd.people = [{ id: 1, x: .1 * t, y: .05 * Math.sin(2 * Math.PI * t / 10) }].concat(t >= 6 ? [{ id: 2, x: .1 * t, y: 3 }] : []) };
        w.crowd.people = []; for (let i = 0; i < 12; i++) w.step({}); w.was.push(new Map(w.crowd.people.map(p => [p.id, [p.x, p.y]]))); w.was.shift();
        const v = (look, id) => { const p = w.near({ look }).find(p => p.id === id); return [p.vx, p.vy] }; console.log(JSON.stringify([v(10, 1), v(3, 1), v(10, 2)]));""", None)
    assert np.allclose(long, [1, 0], atol=1e-6) and abs(short[1]) > 0.05 and np.allclose(new, [1, 0])


def test_a_recording_can_be_driven_through(tmp_path):
    """People follow the recording whatever the robot does, and the robot keeps out of the walls."""
    (tmp_path / "real.js").write_bytes((DEMO.parent / "scripts" / "crossing_real_test.js").read_bytes())
    frames = [[[0, -6 + 0.1 * t, 0.5], [1, 1.0, 6 - 0.12 * t]] + ([[2, 0.0, -1.0]] if t > 70 else []) for t in range(200)]
    seen, gone, path, own, sums = node(tmp_path, """
        const { Replay, reading } = await import('./real.js'); const w = new C.World(1, 0, function () { return new Replay(q, 30) }); const at = () => w.crowd.people.map(p => [p.id, p.x, p.y]);
        const a = at(), v = w.copy(); v.place(2, .5); for (let i = 0; i < 5; i++) v.step({}); const b = v.crowd.people.map(p => p.id); w.place(-5.5, 0); for (let i = 0; i < 10; i++) w.step({}); w.send(0, 5.5); while (w.goal) w.step({ ...C.REACTS, walls: 2 });
        console.log(JSON.stringify([a, b, w.trip.path, at(), reading(q, [30, 50])]));""", frames)
    assert np.allclose(seen, [[0, 1.0, 0.5], [1, 1.0, -2.4]])  # 40 steps after frame 30
    assert gone == [1, 2]  # the first was about to walk over the robot, so they stay away. Someone new still arrives
    assert len(path) > 50
    path = np.array(path)
    assert np.minimum(np.abs(path[:, 0]), np.abs(path[:, 1])).max() < 1.8
    assert sums["n"][0] > 0 and sums["straight"][0] / sums["n"][0] < 1e-6  # these two walk perfectly straight


@pytest.mark.parametrize("kind", ["Timers", "Seekers", "Wild", "Lifelike"])
def test_the_other_crowds_behave(kind, tmp_path):
    deep, inside, pace, a, b, c, walked_into = node(tmp_path, """
        const Kind = K[q]; let deep = 0, n = 0, pace = 0, steps = 0, into = 0;
        for (let s = 0; s < 4; s++) { const w = new Kind(s, 100); for (let t = 0; t < 200; t++) { w.step(null); steps++; const P = w.people.filter(p => Math.abs(p.x) < 6 && Math.abs(p.y) < 6); n += P.length;
          for (const p of P) { pace += Math.hypot(p.vx, p.vy); deep += P.some(o => o !== p && Math.hypot(o.x - p.x, o.y - p.y) < .3) } } }
        const go = (w, bot) => { w = w.copy(); for (let t = 0; t < 30; t++) w.step(bot, true); return w.people.map(p => [p.id, p.x, p.y]) }, w = new C.World(3, 100, Kind).crowd;
        for (let t = 0; t < 150; t++) { w.step({ x: 0, y: 0, vx: 0, vy: 0 }, true); if (t > 30) into += w.people.filter(p => Math.hypot(p.x, p.y) < .35).length }
        console.log(JSON.stringify([deep / n, n / steps, pace / n, go(w, { x: 0, y: 0, vx: 0, vy: 0 }), go(w, { x: 0, y: 0, vx: 0, vy: 0 }), go(w, { x: 2, y: 1, vx: 0, vy: 0 }), into]));""", kind)
    assert deep < 0.02 and 25 < inside < 55 and 0.6 < pace < 1.3
    assert a == b != c
    assert walked_into == 0  # everyone walks round a parked robot


def test_lifelike_people_walk_like_the_recorded_ones(tmp_path):
    """They sway about 0.9 times a second, and turn far less than the usual crowd. The recordings: 2.5 cm, and 26 degrees for the top 2%."""
    lifelike, usual = node(tmp_path, """
        const walk = Kind => { const w = new Kind(5, 100), T = {}; for (let t = 0; t < 400; t++) { w.step(null); for (const p of w.people) if (Math.hypot(p.x, p.y) < 6) (T[p.id] ??= []).push([p.x, p.y]) } return Object.values(T).filter(v => v.length > 60) };
        console.log(JSON.stringify([walk(K.Lifelike), walk(C.Crowd)]));""")

    def cross(a, b):
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    def measure(tracks):
        sway, turns = [], []
        for v in map(np.array, tracks):
            path = np.stack([np.convolve(v[:, k], np.ones(11) / 11, "valid") for k in (0, 1)], 1)
            step = np.gradient(path, axis=0)
            along = step / np.maximum(np.linalg.norm(step, axis=1), 1e-9)[:, None]
            side = cross(along, v[5:-5] - path)
            sway.append(side.std())
            turns += list(np.abs(np.degrees(np.arctan2(cross(along[:-10], along[10:]), (along[:-10] * along[10:]).sum(1)))))
        return np.median(sway), np.percentile(turns, 90)
    sway, turn = measure(lifelike)
    assert 0.018 < sway < 0.032 and turn < 25 < measure(usual)[1]


@pytest.mark.parametrize("page", ["index.html", "first.html"])
def test_the_page_scripts_have_no_typos(page, tmp_path):
    script = (DEMO / page).read_text(encoding="utf-8").split("<script", 1)[1].split(">", 1)[1].split("</script>")[0]
    (tmp_path / "page.mjs").write_text(script, encoding="utf-8")
    done = subprocess.run(["node", "--check", str(tmp_path / "page.mjs")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_bump_pictures_show_the_real_results():
    from scripts.crossing_page_data import page_data

    shown = json.loads((DEMO / "crossings.json").read_text(encoding="utf-8"))
    assert shown == page_data()
    assert [len(s["bumps"]) for s in shown["real"]["sides"]] == [67, 43]  # 3.4% and 2.1% of 2,000, as on the story page
