// Records test crossing 1600 of results/crossing_fixes.json for the What If section of aravkaul.dev, with and without expecting reactions.
// It goes straight across, bumps into nobody, and its two times (12.2 and 13.0 s) are the closest to the averages of the 668 straight test crossings (12.1 and 13.0 s).
//   node --experimental-default-type=module scripts/record_website_crossing.js <output file>
import { World, HALF, REACTS, BLIND } from '../demo/crossing.js'; import { writeFileSync } from 'node:fs';
const CODES = Array.from({ length: 95 }, (_, i) => String.fromCharCode(32 + i)).filter(c => c != '"' && c != '\\'), SEEN = 8.5, SOON = 9, REST = 10;
const two = v => { const n = Math.round(v * 200) + 3960; if (n < 0 || n > 7920) throw Error('too far: ' + v); return CODES[n / 89 | 0] + CODES[n % 89] }, turn = a => CODES[Math.round(((a / 2 / Math.PI) % 1 + 1) % 1 * 88)]; // half centimetres, and 88ths of a turn
const start = new World(3001600, 100); start.place(-HALF, 0); for (let k = 0; k < 10; k++) start.step({});
const record = how => {
  const w = start.copy(), run = { bot: '', people: {}, soon: [], way: [], fans: [] }; w.send(HALF, 0);
  const look = f => {
    run.bot += two(w.bot.x) + two(w.bot.y) + turn(w.bot.yaw);
    for (const p of w.crowd.people) if (Math.max(Math.abs(p.x), Math.abs(p.y)) < SEEN) { const t = run.people[p.id] ??= { f, t: '' }; if (t.t.length !== (f - t.f) * 5) throw Error('a gap in a path'); t.t += two(p.x) + two(p.y) + turn(p.head) }
  };
  look(0); let took = 0;
  for (let f = 0; w.goal; f++) {
    const at = [w.bot.x, w.bot.y]; w.step(how); took = w.trip.t; const { best } = w, knots = path => { const q = [at]; for (let i = 5; i < path.length; i += 6) q.push(path[i]); return q.map(([x, y]) => two(x) + two(y)).join('') };
    run.way.push(knots(best.path)); if (f % 2 === 0) run.fans.push(best.tried.map(r => knots(r.path)).join(''));
    run.soon.push(best.futures[best.futures.length >> 1].map(p => { const i = 2 * SOON, x = p[i], y = p[i + 1]; return Math.max(Math.abs(x), Math.abs(y)) < SEEN ? two(x) + two(y) + turn(Math.atan2(y - p[i - 5], x - p[i - 6])) : '' }).join('')); look(f + 1);
  }
  if (w.trip.bumps.length) throw Error('it bumped into someone');
  return { w, run, look, took };
};
const both = [record(REACTS), record(BLIND)], last = Math.max(...both.map(r => r.took)) + REST;
if (both[0].took !== 122 || both[1].took !== 130) throw Error('not the crossing from the test');
for (const { w, look, took } of both) for (let f = took; f < last; f++) { w.step({}); look(f + 1) }
writeFileSync(process.argv[2], '(window.SCENES||={})["crossing"]=' + JSON.stringify({ last, goal: [HALF, 0], runs: both.map(({ run, took }) => ({ ...run, took, people: Object.values(run.people) })) }) + ';\n');
