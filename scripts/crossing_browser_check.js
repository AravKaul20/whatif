// Drive the browser's own crossing without the page, as a second check on results/crossing_final.json.
// Copy demo/mind.js and demo/crossing.js next to this file, with a package.json holding {"type":"module"}, then: node crossing_browser_check.js
import { World, HALF } from './crossing.js'; import { Worker, isMainThread, workerData, parentPort } from 'node:worker_threads';
const ROBOTS = { 'keeps walking': { wills: [0] }, 'expects reactions': { wills: [.2, .5, .8] }, 'expects, price .3': { wills: [.2, .5, .8], push: .3 } };
const S = [[-HALF, 0], [0, -HALF], [HALF, 0], [0, HALF]];
if (isMainThread) {
  const N = 73, crew = 11; const got = {}; let left = crew; const t0 = Date.now();
  for (let i = 0; i < crew; i++) new Worker(new URL(import.meta.url), { workerData: { from: i * N, n: N } }).on('message', r => { for (const k in r) (got[k] ??= []).push(...r[k]); if (!--left) for (const k in got) { const g = got[k], m = f => (g.reduce((s, x) => s + f(x), 0) / g.length).toFixed(2); console.log(k.padEnd(20), 'hit someone', (100 * m(x => x.hit)).toFixed(0) + '%', ' time', m(x => x.t), ' total speed change it caused', m(x => x.moved), ' people who made way', m(x => x.off), ' late', m(x => x.late), ' ms per plan', m(x => x.ms), ' n', g.length) } });
} else {
  const out = {}; for (let i = 0; i < workerData.n; i++) { const s = workerData.from + i, w0 = new World(90000 + s, 100), a = s % 4, b = (a + 1 + (s >> 2) % 3) % 4; w0.place(...S[a]); for (let k = 0; k < 10; k++) w0.step({});
    for (const k in ROBOTS) { const w = w0.copy(); w.send(...S[b]); const t = performance.now(); while (w.goal) w.step({ ...ROBOTS[k], tries: 48, rounds: 3 }); (out[k] ??= []).push({ hit: +!!w.trip.bumps.length, t: w.trip.t / 10, moved: w.crowd.people.reduce((x, p) => x + (p.gave || 0), 0), off: w.trip.made.size, late: +!!w.trip.late, ms: (performance.now() - t) / (w.trip.t / 3) }) } }
  parentPort.postMessage(out);
}
