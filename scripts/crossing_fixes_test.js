// The final tests of the three fixes, in the usual crowd and in three others. The rules are in docs/plans/the-crossing.md. It drives the page's own code.
// Copy demo/mind.js, demo/crossing.js and demo/crowds.js next to this file, with a package.json holding {"type":"module"}, then:
//   node crossing_fixes_test.js <first crossing> <how many> <people> <result file> [Timers, Seekers or Wild]
import { World, HALF, REACTS, BLIND } from './crossing.js'; import * as CROWDS from './crowds.js'; import { Worker, isMainThread, workerData, parentPort } from 'node:worker_threads'; import { writeFileSync } from 'node:fs';
const ROBOTS = { 'old robot': { wills: [.2, .5, .8], tries: 48, rounds: 3 }, 'new robot': REACTS, 'new robot, no reactions': BLIND };
const S = [[-HALF, 0], [0, -HALF], [HALF, 0], [0, HALF]], CREW = 12;
if (isMainThread) {
  const [from, n, people] = process.argv.slice(2, 5).map(Number), crowd = process.argv[6], rows = []; let next = 0, left = CREW;
  for (let i = 0; i < CREW; i++) {
    const w = new Worker(new URL(import.meta.url), { workerData: { people, crowd } });
    w.on('message', r => { if (r) rows[r.i] = r.out; if (next < n) w.postMessage([next, from + next++]); else { w.terminate(); --left || save() } });
  }
  const save = () => writeFileSync(process.argv[5], JSON.stringify(Object.keys(ROBOTS).map(robot => ({ robot, people, crowd, from, ...Object.fromEntries(['hit', 'took', 'made_way', 'late'].map(k => [k, rows.map(r => r[robot][k])])) }))));
} else {
  parentPort.on('message', ([i, seed]) => {
    const start = new World(seed, workerData.people, CROWDS[workerData.crowd]), a = seed % 4, b = (a + 1 + (seed >> 2) % 3) % 4, out = {}; start.place(...S[a]); for (let k = 0; k < 10; k++) start.step({});
    for (const k in ROBOTS) { const w = start.copy(); w.send(...S[b]); while (w.goal) w.step(ROBOTS[k]); out[k] = { hit: +!!w.trip.bumps.length, took: w.trip.t / 10, made_way: w.trip.made.size, late: +!!w.trip.late } }
    parentPort.postMessage({ i, out });
  });
  parentPort.postMessage(null);
}
