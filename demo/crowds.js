// Three crowds that move by other rules than the one the robot was built and tuned in.
// The robot's code knows nothing about them. The rules for the test are in docs/plans/the-crossing.md.
import { DT, TOUCH } from './mind.js';
import { Crowd, Dice } from './crossing.js';
const CALM = .6, WAIT = 1, CARRY_ON = 2, REACH = 5;

/** Move everyone one step. want: the pull on each person; robot: the part of it that the robot causes. */
function move(crowd, bot, parked, pull) {
  const P = crowd.people, all = P.map((p, i) => {
    const s = bot ? crowd.see(p, bot, parked) : { d: Infinity, turn: 0 }; if (!bot) p.looking = p.avoids = false;
    const x = p.gx - p.x, y = p.gy - p.y, far = Math.max(Math.hypot(x, y), 1e-6), wx = (p.speed * x - p.wander * y) / far, wy = (p.speed * y + p.wander * x) / far;
    const waits = s.sees && !parked && p.kind === WAIT && s.view && s.nearing && s.d < 3;
    return { s, waits, wx, wy, ...pull(p, i, waits ? [0, 0] : [wx, wy], s.sees && p.kind !== CARRY_ON) };
  });
  P.forEach((p, i) => {
    const { s, waits, wx, wy, ax, ay } = all[i]; let { rx, ry } = all[i]; if (waits) { rx -= wx / CALM; ry -= wy / CALM }
    p.vx += ax * DT; p.vy += ay * DT; const slow = Math.min(1, 1.4 * p.speed / Math.max(Math.hypot(p.vx, p.vy), 1e-6)); p.vx *= slow; p.vy *= slow; p.x += p.vx * DT; p.y += p.vy * DT;
    crowd.turn(p, s.turn);
    if (p.avoids) { const x = p.x - bot.x, y = p.y - bot.y, d = Math.max(Math.hypot(x, y), 1e-6), k = 2 * Math.exp((TOUCH - d) / .35) / d; rx += k * x; ry += k * y; p.vx += k * x * DT; p.vy += k * y * DT; p.x += k * x * DT * DT; p.y += k * y * DT * DT } // nobody who sees the robot walks into it
    p.gave = (p.gave || 0) + Math.hypot(rx, ry) * DT;
  });
  crowd.after();
}

/** Bodies that touch push each other apart. */
const touch = (p, q) => { const x = p.x - q.x, y = p.y - q.y, d = Math.max(Math.hypot(x, y), 1e-6), k = d < TOUCH ? 20 * (TOUCH - d) / d : 0; return [k * x, k * y] };

/** People care about how soon they would collide, not about how close they are. The force is from Karamouzas, Skinner and Guy (2014). */
export class Timers extends Crowd {
  step(bot, parked = false) {
    const P = this.people.map(p => ({ ...p })), R = TOUCH + .1;
    const force = (p, q) => {
      const x = q.x - p.x, y = q.y - p.y, near = x * x + y * y; if (near > 64) return [0, 0];
      const vx = p.vx - (q.vx || 0), vy = p.vy - (q.vy || 0), a = vx * vx + vy * vy, b = x * vx + y * vy, c = near - R * R, root = b * b - a * c, [tx, ty] = touch(p, q);
      if (c <= 0 || root <= 0 || a < 1e-6) return [tx, ty]; const s = Math.sqrt(root), t = (b - s) / a; if (t <= 0 || t > 6) return [tx, ty];
      const k = -1.5 * Math.exp(-t / 3) / (a * t * t) * (2 / t + 1 / 3); let fx = k * (vx - (vx * b - x * a) / s), fy = k * (vy - (vy * b - y * a) / s); const big = Math.hypot(fx, fy); if (big > 5) { fx *= 5 / big; fy *= 5 / big }
      return [fx + tx, fy + ty];
    };
    move(this, bot, parked, (p, i, want, reacts) => {
      let ax = (want[0] - p.vx) / CALM, ay = (want[1] - p.vy) / CALM, rx = 0, ry = 0;
      P.forEach((q, j) => { if (j !== i) { const f = force(P[i], q); ax += f[0]; ay += f[1] } });
      if (reacts) { [rx, ry] = force(P[i], bot); ax += rx; ay += ry }
      return { ax, ay, rx, ry };
    });
  }
}

/** People look along 15 directions, pick the one that gets them closest to where they are going before they would hit someone, and slow down
 *  when that is near. No pushing at a distance at all. After Moussaïd, Helbing and Theraulaz (2011). */
export class Seekers extends Crowd {
  step(bot, parked = false) {
    const P = this.people.map(p => ({ ...p })), R = TOUCH + .05;
    const best = (p, others, want) => {
      const speed = Math.hypot(want[0], want[1]); if (speed < 1e-6) return [0, 0]; const to = Math.atan2(want[1], want[0]); let pick = [0, 0], low = Infinity;
      for (let k = -7; k <= 7; k++) {
        const a = to + k * 75 / 7 * Math.PI / 180, cx = Math.cos(a), cy = Math.sin(a); let free = REACH;
        for (const q of others) { // how far until they would touch, if everyone else walks on as they are
          const x = q.x - p.x, y = q.y - p.y, vx = speed * cx - (q.vx || 0), vy = speed * cy - (q.vy || 0), b = x * vx + y * vy; if (b <= 0) continue;
          const m = vx * vx + vy * vy, c = x * x + y * y - R * R, root = b * b - m * c; if (c <= 0) { free = 0; break } if (root > 0) free = Math.min(free, (b - Math.sqrt(root)) / m * speed);
        }
        const cost = REACH * REACH + free * free - 2 * REACH * free * Math.cos(a - to); if (cost < low - 1e-9 || cost < low + 1e-9 && Math.abs(k) < Math.abs(pick[2])) { low = cost; const v = Math.min(speed, free / .5); pick = [v * cx, v * cy, k] }
      }
      return pick;
    };
    move(this, bot, parked, (p, i, want, reacts) => {
      const me = P[i], others = P.filter((q, j) => j !== i && (q.x - me.x) ** 2 + (q.y - me.y) ** 2 < REACH * REACH), alone = best(me, others, want), go = reacts && Math.hypot(bot.x - me.x, bot.y - me.y) < REACH ? best(me, [...others, bot], want) : alone;
      let ax = (go[0] - p.vx) / .5, ay = (go[1] - p.vy) / .5; for (const q of others) { const f = touch(me, q); ax += f[0]; ay += f[1] }
      return { ax, ay, rx: (go[0] - alone[0]) / .5, ry: (go[1] - alone[1]) / .5 };
    });
  }
}

/** The usual crowd, but people walk in groups, stop dead, change their minds, and some come over to look at the robot. */
export class Wild extends Crowd {
  constructor(seed, busy) { super(seed, busy / 1.45); this.bring() } // 1.45 people in a group, on average
  arrive() { const p = super.arrive(), k = this.dice.next(); return this.extra({ ...p, friends: k < .65 ? 0 : k < .9 ? 1 : 2 }) }
  /** A third arrive with one or two friends beside them, walking at the same speed. */
  bring() {
    for (const p of [...this.people]) for (; p.friends > 0; p.friends--) { const s = .65 * p.friends, x = -p.ay * s, y = p.ax * s, f = Crowd.prototype.arrive.call(this); this.people.push(this.extra({ ...f, ax: p.ax, ay: p.ay, x: p.x + x, y: p.y + y, vx: p.vx, vy: p.vy, gx: p.gx + x, gy: p.gy + y, speed: p.speed, body: p.body, head: p.head })) }
  }
  after() { super.after(); this.bring() }
  extra(p) { return Object.assign(p, { pace: p.speed, luck: p.id * 104729 + 7, stop: 0, curious: new Dice(p.id * 31 + 5).next() < .15, stare: 0 }) }
  step(bot, parked = false) {
    const back = [];
    for (const p of this.people) {
      const d = new Dice(p.luck); if (p.stop > 0) p.stop--; else if (d.next() < DT / 15) p.stop = 10 + d.next() * 20 | 0; // stops for 1 to 3 seconds, about every 15 seconds
      if (d.next() < DT / 20 && Math.abs(p.x) < 5 && Math.abs(p.y) < 5) { const s = d.next() < .5 ? 1 : -1; [p.ax, p.ay] = [-s * p.ay, s * p.ax]; p.gx = p.x + 60 * p.ax; p.gy = p.y + 60 * p.ay } // turns left or right instead
      p.luck = d.s; p.speed = p.stop ? Math.max(.05, p.speed - .3) : Math.min(p.pace, p.speed + .2);
      if (bot && !parked && p.curious && p.avoids && p.stare < 30 && Math.hypot(p.x - bot.x, p.y - bot.y) < 4) { p.stare++; back.push([p, p.gx, p.gy, p.kind]); p.gx = bot.x; p.gy = bot.y; p.kind = 0 } // comes over for up to 3 seconds
    }
    super.step(bot, parked); for (const [p, x, y, k] of back) { p.gx = x; p.gy = y; p.kind = k }
  }
}
