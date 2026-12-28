// The robot among recorded people. The rules are in docs/plans/the-crossing.md. It drives the page's own code.
// Copy demo/mind.js, demo/crossing.js and demo/crowds.js next to this file, with a package.json holding {"type":"module"}, then:
//   node crossing_real_test.js <recordings from make_crossing_recordings.py> <result file>
//   node crossing_real_test.js simulate <file>     makes recordings of our own simulated crowd, to compare with
import { DT, FUTURE } from './mind.js'; import { World, Crowd, onTheirOwn, REACTS, BLIND } from './crossing.js';
import { Worker, isMainThread, workerData, parentPort } from 'node:worker_threads'; import { readFileSync, writeFileSync } from 'node:fs';
const OLD = { wills: [.2, .5, .8], tries: 48, rounds: 3 };
const ROBOTS = { 'first version': OLD, 'page robot': REACTS, 'first version, no reactions': { ...OLD, wills: [0] }, 'page robot, no reactions': BLIND, 'page robot, no reactions, people do not avoid each other': { ...BLIND, dodge: 0 } };
const WAIT = 50; // World lets 4 s pass and the robot watches for 1 s, so the replay begins this much before the start

/** A crowd that follows a recording and never notices the robot. Whoever is taken away stays away. */
export class Replay {
  constructor(frames, t) { this.frames = frames; this.t = t; this.people = this.at(t).map(p => this.person(p)) }
  at(t) { return this.frames[t] || [] }
  person([id, x, y], old) { return { id, x, y, vx: old ? (x - old.x) / DT : 0, vy: old ? (y - old.y) / DT : 0, gave: 0 } }
  copy() { return Object.assign(Object.create(Replay.prototype), this, { people: this.people.map(p => ({ ...p })) }) }
  step() {
    const here = new Map(this.people.map(p => [p.id, p])), before = new Set(this.at(this.t).map(p => p[0]));
    this.people = this.at(++this.t).filter(p => here.has(p[0]) || !before.has(p[0])).map(p => this.person(p, here.get(p[0])));
  }
}

/** How far off are the robot's guesses about where people will be, in metres added up, 0.5, 1, 1.5, 2 and 3 s ahead? No robot here. */
export function reading(frames, times) {
  const AT = [5, 10, 15, 20, 30], out = { n: AT.map(() => 0), straight: AT.map(() => 0), avoids: AT.map(() => 0) };
  for (const t of times) {
    const was = new Map((frames[t - 3] || []).map(p => [p[0], p])), all = (frames[t] || []).filter(p => was.has(p[0])).map(([id, x, y]) => ({ id, x, y, vx: (x - was.get(id)[1]) / (3 * DT), vy: (y - was.get(id)[2]) / (3 * DT) }));
    const guess = { straight: onTheirOwn(all, 0), avoids: onTheirOwn(all, REACTS.dodge) };
    AT.forEach((k, j) => { const then = new Map((frames[t + k] || []).map(p => [p[0], p])); all.forEach((p, i) => { const q = then.get(p.id); if (!q) return; out.n[j]++; for (const g in guess) out[g][j] += Math.hypot(guess[g][i][2 * k - 2] - q[1], guess[g][i][2 * k - 1] - q[2]) }) });
  }
  return out;
}

function drive(run, t, from, to, seed) {
  const start = new World(seed, 0, function () { return new Replay(run.frames, t - WAIT) }), out = {}; start.place(...run.sides[from]); for (let k = 0; k < 10; k++) start.step({});
  for (const name in ROBOTS) {
    const w = start.copy(), how = { ...ROBOTS[name], walls: 2 }; let hit = 0, any = 0, touching = new Set(), wall = 0, closest = 9; w.send(...run.sides[to]);
    while (w.goal && w.trip.t < 250) {
      w.step(how); const b = w.bot; wall = Math.max(wall, Math.min(Math.abs(b.x), Math.abs(b.y)) - 1.75);
      for (const p of w.crowd.people) closest = Math.min(closest, Math.hypot(p.x - b.x, p.y - b.y));
      for (const id of w.trip.touching) if (!touching.has(id)) { any++; const p = w.crowd.people.find(p => p.id === id), x = p.x - b.x, y = p.y - b.y; if ((b.vx * x + b.vy * y) / Math.max(Math.hypot(x, y), 1e-6) > .2) hit++ } // the robot was driving at them, rather than being walked into
      touching = w.trip.touching;
    }
    out[name] = { hit: +!!hit, touched: +!!any, took: w.trip.t / 10, late: +!w.trip.done, closest: +closest.toFixed(3), wall: +wall.toFixed(2) };
  }
  return out;
}

if (isMainThread && process.argv[2] === 'simulate') {
  const out = {};
  for (const busy of [60, 100, 140]) for (const s of [1, 2]) {
    const c = new Crowd(7500000 + 10 * busy + s, busy), frames = []; for (let t = 0; t < 1050; t++) { c.step(null); if (t >= 50) frames.push(c.people.map(p => [p.id, p.x, p.y])) }
    out[`simulated ${busy}, ${s}`] = { frames, starts: [...Array(11)].map((_, i) => 10 + 80 * i), sides: [[-5.5, 0], [0, -5.5], [5.5, 0], [0, 5.5]] };
  }
  writeFileSync(process.argv[3], JSON.stringify(out));
} else if (isMainThread && process.argv[2]) {
  const data = JSON.parse(readFileSync(process.argv[2])), jobs = [], rows = [], read = []; let next = 0, left = 12;
  for (const run in data) data[run].starts.forEach((t, i) => { const n = data[run].sides.length; for (let from = 0; from < n; from++) jobs.push([run, t, from, (from + 1 + (i + from) % (n - 1)) % n]); read.push({ run, t, ...reading(data[run].frames, [t, t + 5, t + 10, t + 15]) }) });
  for (let i = 0; i < 12; i++) { const w = new Worker(new URL(import.meta.url), { workerData: data }); w.on('message', r => { if (r) rows[r[0]] = r[1]; if (next < jobs.length) w.postMessage([next, jobs[next++]]); else { w.terminate(); --left || writeFileSync(process.argv[3], JSON.stringify({ read, drives: jobs.map(([run, t, from, to], i) => ({ run, t, from, to, ...rows[i] })) })) } }) }
} else if (!isMainThread) {
  parentPort.on('message', ([i, [run, t, from, to]]) => parentPort.postMessage([i, drive(workerData[run], t, from, to, 7000000 + i)])); parentPort.postMessage(null);
}
