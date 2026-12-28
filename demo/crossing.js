// The busy crossing and the robot that plans its way through, in plain JavaScript.
// The same rules as src/whatif/crossing.py and src/whatif/street.py. tests/test_crossing_page.py checks that.
// One difference: here people keep arriving for as long as the page is open.
import { DT, FUTURE, KNOTS, TOUCH, roll } from './mind.js';

export const HALF = 6, LANE = 2.5, NEAREST = 12, ARRIVED = .5, ASIDE = 0, WAIT = 1, CARRY_ON = 2;
export const MADE_WAY = 1; // m/s. Someone made way if the robot itself changed their speed and direction by this much in all
const SEE = 100 * Math.PI / 180, FAR = 8, CALM = .6, TOP_SPEED = 1.2, TOP_TURN = Math.PI / 2, OUT = 10, WINDOW = 34;
const WAYS = [[1, 0], [0, 1], [-1, 0], [0, -1]];
const clip = (v, a, b) => Math.min(b, Math.max(a, v)), wrap = a => a - 2 * Math.PI * Math.floor((a + Math.PI) / (2 * Math.PI));

/** Dice that can be copied, so that the same crowd can be played again with another robot. */
export class Dice {
  constructor(seed) { this.s = seed >>> 0 }
  next() { let t = this.s = this.s + 0x6d2b79f5 >>> 0; t = Math.imul(t ^ t >>> 15, t | 1); t ^= t + Math.imul(t ^ t >>> 7, t | 61); return ((t ^ t >>> 14) >>> 0) / 4294967296 }
  between(a, b) { return a + (b - a) * this.next() }
  normal() { return Math.sqrt(-2 * Math.log(1 - this.next())) * Math.cos(2 * Math.PI * this.next()) }
}

export class Crowd {
  /** busy: how many people pass the middle in 34 seconds, as in crossing.py. */
  constructor(seed, busy) {
    this.dice = new Dice(seed); this.busy = busy; this.people = []; this.count = 0;
    for (let i = this.poisson(busy * 25 / WINDOW); i--;) { const p = this.arrive(), d = this.dice.between(-12.5, 12.5) * p.speed; if (Math.abs(d) < OUT) { p.x += p.ax * (OUT + d); p.y += p.ay * (OUT + d); this.people.push(p) } }
  }
  poisson(mean) { let n = 0; for (let p = this.dice.next(), stop = Math.exp(-mean); p > stop; n++) p *= this.dice.next(); return n }
  arrive() {
    const d = this.dice, [ax, ay] = WAYS[d.next() * 4 | 0], speed = d.between(.8, 1.5), off = d.between(-LANE, LANE), k = d.next(), a = Math.atan2(ay, ax);
    const mx = -ay * off, my = ax * off; // where they pass the middle line
    return { id: this.count++, ax, ay, x: mx - ax * OUT, y: my - ay * OUT, vx: ax * speed, vy: ay * speed, gx: mx + ax * 60, gy: my + ay * 60, speed, kind: k < .5 ? ASIDE : k < .8 ? WAIT : CARRY_ON,
      patience: -.6 * Math.log(1 - d.next()), shown: 0, push: d.between(1.5, 4), body: a, head: a, wander: 0, glance: 0, looks: false, clock: d.next() * 8 | 0 };
  }
  copy() { const c = Object.create(Object.getPrototypeOf(this)); return Object.assign(c, this, { dice: new Dice(this.dice.s), people: this.people.map(p => ({ ...p })) }) }
  /** What a person makes of the robot. shown grows until it passes their patience, and then they have noticed it. */
  see(p, bot, parked) {
    const x = p.x - bot.x, y = p.y - bot.y, d = Math.hypot(x, y), turn = wrap(Math.atan2(-y, -x) - p.body), view = Math.abs(turn) < SEE, nearing = (p.vx - bot.vx) * x + (p.vy - bot.vy) * y < 0;
    if (view) p.shown += DT * clip(1 - d / FAR, 0, 1) * (nearing ? 1 : .3);
    const sees = parked || p.shown > p.patience; p.looking = sees && view && p.looks; p.avoids = sees; return { x, y, d, turn, view, nearing, sees };
  }
  /** Move the body and head after a step. look: where the robot is, seen from the body. */
  turn(p, look) {
    const pace = Math.hypot(p.vx, p.vy); if (pace > .15) p.body = wrap(p.body + wrap(Math.atan2(p.vy, p.vx) - p.body) * DT / .3);
    p.head = wrap(p.head + wrap(p.body + (p.looking ? look : p.glance) - p.head) * DT / .2);
  }
  /** Chance, people who leave and people who arrive. Each person has dice of their own, so that the robot never changes what anyone else does by chance. */
  after() {
    for (const p of this.people) { p.dice ??= p.id * 7919 + 13; const d = new Dice(p.dice); p.wander = .95 * p.wander + .03 * d.normal(); if (++p.clock % 8 === 0) { p.glance = .35 * d.normal(); p.looks = d.next() < .6 } p.dice = d.s }
    this.people = this.people.filter(p => p.x * p.ax + p.y * p.ay < OUT);
    for (let k = this.poisson(this.busy * DT / WINDOW); k--;) this.people.push(this.arrive());
  }
  /** A tenth of a second. bot: { x, y, vx, vy }, or null for no robot. A parked robot is like a lamppost: everyone walks round it, and nobody waits for it. */
  step(bot, parked = false) {
    const { people: P } = this, n = P.length, fx = new Float64Array(n), fy = new Float64Array(n);
    for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) { // people avoid each other
      const x = P[i].x - P[j].x, y = P[i].y - P[j].y; let d = x * x + y * y; if (d > 16) continue; d = Math.sqrt(d);
      const f = 2 * Math.exp((TOUCH - d) / .35) / Math.max(d, 1e-6); fx[i] += f * x; fy[i] += f * y; fx[j] -= f * x; fy[j] -= f * y;
    }
    const speed = bot ? Math.max(Math.hypot(bot.vx, bot.vy), 1e-6) : 1;
    for (let i = 0; i < n; i++) {
      const p = P[i]; let tx = p.gx - p.x, ty = p.gy - p.y; const far = Math.max(Math.hypot(tx, ty), 1e-6); tx /= far; ty /= far;
      let wx = p.speed * tx - p.wander * ty, wy = p.speed * ty + p.wander * tx, look = 0, rx = 0, ry = 0; // r: what the robot itself makes them do
      if (bot) {
        const { x, y, d, turn, view, nearing, sees } = this.see(p, bot, parked), e = Math.max(d, 1e-6), ux = x / e, uy = y / e; look = turn;
        if (sees && !parked && p.kind === WAIT && view && nearing && d < 3) { rx = -wx / .6; ry = -wy / .6; wx = wy = 0 }
        if (sees && p.kind !== CARRY_ON) { // the robot pushes along the gap, and a little to the side it is not heading for
          const cx = bot.vx / speed, cy = bot.vy / speed, k = ux * cx + uy * cy, s = p.push * Math.exp((TOUCH - d) / .8) * (view ? 1 : .3); const a = s * (2 * ux - k * cx), b = s * (2 * uy - k * cy); fx[i] += a; fy[i] += b; rx += a; ry += b;
        }
      } else p.looking = p.avoids = false;
      p.vx += (fx[i] + (wx - p.vx) / .6) * DT; p.vy += (fy[i] + (wy - p.vy) / .6) * DT;
      const slow = Math.min(1, 1.4 * p.speed / Math.max(Math.hypot(p.vx, p.vy), 1e-6)); p.vx *= slow; p.vy *= slow; p.x += p.vx * DT; p.y += p.vy * DT;
      this.turn(p, look);
      if (p.avoids) { // nobody who sees the robot walks into it
        const x = p.x - bot.x, y = p.y - bot.y, d = Math.max(Math.hypot(x, y), 1e-6), s = 2 * Math.exp((TOUCH - d) / .35) / d * DT; rx += s * x / DT; ry += s * y / DT; p.vx += s * x; p.vy += s * y; p.x += s * x * DT; p.y += s * y * DT;
      }
      p.gave = (p.gave || 0) + Math.hypot(rx, ry) * DT;
    }
    this.after();
  }
}

/** Imagine the nearest people for one robot path. Returns [futures][person] = Float64Array of x, y, x, y, ...
 *  near: [{ x, y, vx, vy }]. from: where the robot is now. wills: how much people make way, one future for each.
 *  The robot's rule, which is not how the crowd works: people look ahead to the closest moment and move away from
 *  where the robot will then be. The same sums as makes_way in crossing.py, written out because this is the slow part. */
export function imagine(path, near, from, wills) {
  const own = near.map(p => p.own || onTheirOwn([p])[0]);
  return wills.map(w => near.map((p, i) => {
    const out = new Float64Array(2 * FUTURE), pull = DT / CALM, B = own[i]; let ux = 0, uy = 0, dx = 0, dy = 0, bx = from[0], by = from[1], qx = p.x, qy = p.y; // u, d: the speed and distance the robot adds
    for (let t = 0; t < FUTURE; t++) {
      const hx = path[t][0], hy = path[t][1];
      if (w) {
        const vx = (B[2 * t] - qx) / DT + ux, vy = (B[2 * t + 1] - qy) / DT + uy, gx = hx - qx - dx, gy = hy - qy - dy; let a = -ux * pull, b = -uy * pull;
        if (gx * gx + gy * gy < 25) {
          const cx = (hx - bx) / DT - vx, cy = (hy - by) / DT - vy; let when = -(gx * cx + gy * cy) / (cx * cx + cy * cy + 1e-6); when = when < 0 ? 0 : when > 3 ? 3 : when;
          const mx = gx + cx * when, my = gy + cy * when, miss = mx * mx + my * my;
          if (miss < 1.44) { const far = Math.max(Math.sqrt(miss), .05), k = 3 * w * DT * (1 - far / 1.2) * (1 - when / 3) / far; a -= mx * k; b -= my * k }
        }
        ux += a; uy += b;
      }
      dx += ux * DT; dy += uy * DT; bx = hx; by = hy; qx = B[2 * t]; qy = B[2 * t + 1]; out[2 * t] = qx + dx; out[2 * t + 1] = qy + dy;
    }
    return out;
  }));
}

/** Where people would go if there were no robot. With neither of these they walk straight on.
 *  dodge: how strongly they make way for each other. follow: how fast they take on the pace of people near them who walk the same way. */
export function onTheirOwn(people, dodge = 0, follow = 0) {
  const P = people.map(p => ({ x: p.x, y: p.y, vx: p.vx, vy: p.vy, wx: p.vx, wy: p.vy, a: 0, b: 0, out: new Float64Array(2 * FUTURE) }));
  for (let t = 0; t < FUTURE; t++) {
    if (dodge) for (const p of P) {
      p.a = (p.wx - p.vx) / CALM; p.b = (p.wy - p.vy) / CALM;
      for (const q of P) {
        const gx = q.x - p.x, gy = q.y - p.y; if (q === p || gx * gx + gy * gy > 9) continue;
        const cx = q.vx - p.vx, cy = q.vy - p.vy, when = clip(-(gx * cx + gy * cy) / (cx * cx + cy * cy + 1e-6), 0, 2), mx = gx + cx * when, my = gy + cy * when, far = Math.max(Math.sqrt(mx * mx + my * my), .05);
        if (far < .8) { const k = dodge * (1 - far / .8) * (1 - when / 2) / far; p.a -= mx * k; p.b -= my * k }
      }
    }
    if (follow) for (const p of P) {
      const s = Math.hypot(p.vx, p.vy) + 1e-6; let n = 0, a = 0, b = 0;
      for (const q of P) { const gx = q.x - p.x, gy = q.y - p.y; if (q !== p && gx * gx + gy * gy < 4 && gx * p.vx + gy * p.vy > 0 && q.vx * p.vx + q.vy * p.vy > .3 * s * s) { n++; a += q.vx - p.vx; b += q.vy - p.vy } }
      if (!dodge) p.a = p.b = 0; if (n) { p.a += follow * a / n; p.b += follow * b / n }
    }
    for (const p of P) { p.vx += p.a * DT; p.vy += p.b * DT; p.x += p.vx * DT; p.y += p.vy * DT; p.out[2 * t] = p.x; p.out[2 * t + 1] = p.y }
  }
  return P.map(p => p.out);
}

/** How bad a path is, in metres of progress. push: the price of moving people off a straight line, per metre.
 *  fade: how much less a bump counts at the far end of the path, where the robot's guesses are often wrong.
 *  walls: half the width of the corridors, if the crossing has walls. Driving into one costs as much as a bump. */
export function price(path, futures, near, goal, push = 0, fade = 0, walls = 0) {
  let there = FUTURE, sum = 0, end = 0;
  for (let t = 0; t < FUTURE && there === FUTURE; t++) { const x = path[t][0] - goal[0], y = path[t][1] - goal[1], d = Math.sqrt(x * x + y * y); if (d < ARRIVED) { there = t; end = 0 } else { sum += d; end = d } }
  let c = end + .2 * sum / FUTURE;
  if (walls) for (let t = 0; t < there; t++) if (Math.min(Math.abs(path[t][0]), Math.abs(path[t][1])) > walls - TOUCH / 2) { c += 10; break }
  for (const f of futures) {
    let hit = 0, close = 0, moved = 0;
    for (let t = 0; t < there; t++) {
      const px = path[t][0], py = path[t][1]; let g = Infinity; for (let i = 0; i < f.length; i++) { const x = f[i][2 * t] - px, y = f[i][2 * t + 1] - py, d = x * x + y * y; if (d < g) g = d }
      if (g < (TOUCH + .5) ** 2) { g = Math.sqrt(g); if (g < TOUCH + .1) hit = Math.max(hit, 1 - fade * t / FUTURE); close += Math.min(1, (TOUCH + .5 - g) / .5) ** 2 * DT }
    }
    if (push) for (let i = 0; i < f.length; i++) { const p = near[i], q = f[i]; let most = 0; for (let t = 0; t < FUTURE; t++) { const x = q[2 * t] - p.x - p.vx * (t + 1) * DT, y = q[2 * t + 1] - p.y - p.vy * (t + 1) * DT, d = x * x + y * y; if (d > most) most = d } moved += Math.sqrt(most) }
    c += (10 * hit + close + push * moved) / futures.length;
  }
  return c;
}

/** Try many paths, imagine the people for each, keep the best, repeat. Returns the best one, and all the first tries to draw. */
export function plan(bot, goal, near, { wills, push = 0, fade = 0, walls = 0, start = null, tries = 48, rounds = 3, keep = 8, dice }) {
  const straight = [...Array(KNOTS)].map((_, k) => [TOP_SPEED, k ? 0 : clip(wrap(Math.atan2(goal[1] - bot.y, goal[0] - bot.x) - bot.yaw) / .5, -TOP_TURN, TOP_TURN)]);
  let middle = start || straight, spread = middle.map(() => [.5, .8]), best = { price: Infinity, actions: middle }, seen = [];
  for (let r = 0; r < rounds; r++) {
    const all = [...Array(tries)].map((_, i) => {
      const actions = i === 0 ? best.actions : i === 1 ? straight : i === 2 ? straight.map(() => [0, 0]) : middle.map((m, k) => [clip(m[0] + spread[k][0] * dice.normal(), 0, TOP_SPEED), clip(m[1] + spread[k][1] * dice.normal(), -TOP_TURN, TOP_TURN)]);
      const path = roll(bot, actions), futures = imagine(path, near, [bot.x, bot.y], wills); return { actions, path, futures, price: price(path, futures, near, goal, push, fade, walls) };
    }).sort((a, b) => a.price - b.price);
    if (all[0].price < best.price) best = all[0]; if (!r) seen = all.map(a => ({ path: a.path, price: a.price }));
    const top = all.slice(0, keep).map(a => a.actions);
    middle = straight.map((_, k) => [0, 1].map(j => top.reduce((s, a) => s + a[k][j], 0) / keep));
    spread = straight.map((_, k) => [0, 1].map(j => Math.sqrt(top.reduce((s, a) => s + (a[k][j] - middle[k][j]) ** 2, 0) / keep) + .05));
  }
  return { ...best, tried: seen };
}

/** The two robots on the page. They differ only in whether people react to them. */
export const REACTS = { wills: [.2, .5, .8], dodge: 3, fade: .7, every: 1, tries: 48, rounds: 3 }, BLIND = { ...REACTS, wills: [0] };

/** One crossing with its robot. The robot sees where people are and were, and nothing else about them. */
export class World {
  constructor(seed, busy, Kind = Crowd) { this.crowd = new Kind(seed, busy); this.bot = { x: 0, y: -HALF, yaw: Math.PI / 2, speed: 0, vx: 0, vy: 0 }; this.goal = null; this.t = 0; this.was = []; this.dice = new Dice(seed + 1); this.trip = null; for (let i = 0; i < 40; i++) this.step({}) }
  copy() { const w = Object.create(World.prototype); return Object.assign(w, this, { crowd: this.crowd.copy(), bot: { ...this.bot }, was: this.was.slice(), dice: new Dice(this.dice.s), trip: null, best: null }) }
  /** Put the robot down here. Anyone about to walk over that spot is taken away, as in clear_start in crossing.py. */
  place(x, y) { this.bot = { ...this.bot, x, y, speed: 0, vx: 0, vy: 0 }; this.goal = this.trip = this.best = null; this.crowd.people = this.crowd.people.filter(p => { for (let t = 0; t < 2.5; t += DT) if (Math.hypot(p.x + p.vx * t - x, p.y + p.vy * t - y) < 1) return false; return true }) }
  send(x, y) { this.goal = [x, y]; this.best = null; this.k = 0; for (const p of this.crowd.people) p.gave = 0; this.trip = { t: 0, path: [[this.bot.x, this.bot.y]], made: new Set(), touching: new Set(), bumps: [] } }
  /** The nearest people, with their speed and where they would go on their own. look: how many tenths of a second their
   *  speed is measured over, or as long as they have been in view if that is shorter. */
  near({ dodge, follow, look = 3 }) {
    const b = this.bot, last = this.was.length - 1;
    const all = this.crowd.people.map(p => { let k = look; while (k > 3 && !this.was[last - k]?.has(p.id)) k--; const q = this.was[last - k]?.get(p.id); return { id: p.id, x: p.x, y: p.y, vx: q ? (p.x - q[0]) / (k * DT) : 0, vy: q ? (p.y - q[1]) / (k * DT) : 0, d: Math.hypot(p.x - b.x, p.y - b.y) } }).sort((p, q) => p.d - q.d).slice(0, 2 * NEAREST), own = onTheirOwn(all, dodge, follow);
    return all.slice(0, NEAREST).map((p, i) => ({ ...p, own: own[i] }));
  }
  /** A tenth of a second. how: { wills, push, fade, walls, dodge, follow, look, tries, rounds, every: how many tenths of a second it follows a plan for }. */
  step(how) {
    const { bot, trip } = this;
    this.was.push(new Map(this.crowd.people.map(p => [p.id, [p.x, p.y]]))); if (this.was.length > 11) this.was.shift();
    if (this.goal && this.k % (how.every || 3) === 0) { this.best = { ...plan(bot, this.goal, this.near(how), { ...how, start: this.best?.actions, dice: this.dice }), at: this.t }; this.k = 0 }
    this.crowd.step(bot, !this.goal); this.t++;
    if (!this.goal) return;
    const [x, y, yaw, speed] = this.best.path[this.k++]; this.bot = { x, y, yaw, speed, vx: (x - bot.x) / DT, vy: (y - bot.y) / DT };
    trip.t++; trip.path.push([x, y]);
    const now = new Set();
    for (const p of this.crowd.people) {
      if (p.gave > MADE_WAY) trip.made.add(p.id);
      if (Math.hypot(p.x - x, p.y - y) < TOUCH) { now.add(p.id); if (!trip.touching.has(p.id)) trip.bumps.push([x, y, trip.t]) }
    }
    trip.touching = now;
    if (Math.hypot(x - this.goal[0], y - this.goal[1]) < ARRIVED) { this.goal = null; this.bot.speed = this.bot.vx = this.bot.vy = 0; trip.done = true } else if (trip.t >= 400) { this.goal = null; trip.late = true; this.bot.vx = this.bot.vy = 0 }
  }
}
