// The final tests of the three fixes, in the usual crowd and in three others. The rules are in docs/plans/the-crossing.md. It drives the page's own code.
// Copy demo/mind.js, demo/crossing.js and demo/crowds.js next to this file, with a package.json holding {"type":"module"}, then:
//   node crossing_fixes_test.js <first crossing> <how many> <people> <result file> [Crowd, Timers, Seekers, Wild or Lifelike] [rule: the robots of the lifelike test]
import { World, Crowd, HALF } from './crossing.js'; import * as CROWDS from './crowds.js'; import { Worker, isMainThread, workerData, parentPort } from 'node:worker_threads'; import { writeFileSync } from 'node:fs';
const OLD = { wills: [.2, .5, .8], tries: 48, rounds: 3 }, FIXED = { ...OLD, dodge: 3, fade: .7, every: 1 }, NEW = { ...FIXED, dodge: 0, look: 10, follow: .4 };
const RULE = { 'first version': OLD, before: FIXED, 'new rule': NEW, 'longer look only': { ...NEW, follow: 0 }, 'new rule, no reactions': { ...NEW, wills: [0] } };
const ROBOTS = (isMainThread ? process.argv[7] : workerData.which) === 'rule' ? RULE : { 'old robot': OLD, 'new robot': FIXED, 'new robot, no reactions': { ...FIXED, wills: [0] } };
const S = [[-HALF, 0], [0, -HALF], [HALF, 0], [0, HALF]], CREW = 12;
if (isMainThread) {
  const [from, n, people] = process.argv.slice(2, 5).map(Number), crowd = process.argv[6], rows = []; let next = 0, left = CREW;
  for (let i = 0; i < CREW; i++) {
    const w = new Worker(new URL(import.meta.url), { workerData: { people, crowd, which: process.argv[7] } });
    w.on('message', r => { if (r) rows[r.i] = r.out; if (next < n) w.postMessage([next, from + next++]); else { w.terminate(); --left || save() } });
  }
  const save = () => writeFileSync(process.argv[5], JSON.stringify(Object.keys(ROBOTS).map(robot => ({ robot, people, crowd, from, ...Object.fromEntries(['hit', 'took', 'made_way', 'late'].map(k => [k, rows.map(r => r[robot][k])])) }))));
} else {
  parentPort.on('message', ([i, seed]) => {
    const start = new World(seed, workerData.people, { Crowd, ...CROWDS }[workerData.crowd]), a = seed % 4, b = (a + 1 + (seed >> 2) % 3) % 4, out = {}; start.place(...S[a]); for (let k = 0; k < 10; k++) start.step({});
    for (const k in ROBOTS) { const w = start.copy(); w.send(...S[b]); while (w.goal) w.step(ROBOTS[k]); out[k] = { hit: +!!w.trip.bumps.length, took: w.trip.t / 10, made_way: w.trip.made.size, late: +!!w.trip.late } }
    parentPort.postMessage({ i, out });
  });
  parentPort.postMessage(null);
}
