// The trained model and the planner, in plain JavaScript, so that a page can run them on whoever is playing.
// The same sums as src/whatif/model.py and src/whatif/planner.py for one person. tests/test_mind.py checks that.
export const DT = .1, HISTORY = 10, FUTURE = 30, KNOTS = 6, TOUCH = .5;
const W = 64, HEADS = 4, D = W / HEADS, FF = 256, NOISE = 16, LAYERS = 2, CHUNK = 4, MEETING = HISTORY + FUTURE, MOST = 1 + 3 * MEETING / CHUNK + MEETING, TOP_SPEED = 1.2, TOP_TURN = Math.PI / 2;

// GELU from a table: exact to about 1e-6, and much quicker than working out erf each time.
const G0 = -8, GN = 512, GT = new Float32Array(16 * GN + 2);
{ // the running integral of the normal density gives the normal distribution
  let c = 0; const f = x => Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI), sub = 8, h = 1 / GN / sub;
  for (let i = 0; i < GT.length; i++) { const x = G0 + i / GN; GT[i] = x * c; for (let j = 0; j < sub; j++) { const a = x + j * h; c += h * (f(a) + 4 * f(a + h / 2) + f(a + h)) / 6 } }
}
const gelu = x => { if (x <= G0) return 0; if (x >= 8) return x; const p = (x - G0) * GN, i = p | 0; return GT[i] + (GT[i + 1] - GT[i]) * (p - i) };

function linear(w, b, x, xo, nIn, y, yo, nOut) { // y = Wx + b
  for (let i = 0, k = 0; i < nOut; i++) {
    let s = b[i], j = 0;
    for (; j < nIn; j += 4, k += 4) s += w[k] * x[xo + j] + w[k + 1] * x[xo + j + 1] + w[k + 2] * x[xo + j + 2] + w[k + 3] * x[xo + j + 3];
    y[yo + i] = s;
  }
}
function norm(g, b, x, xo, y) {
  let m = 0, v = 0; for (let i = 0; i < W; i++) m += x[xo + i]; m /= W;
  for (let i = 0; i < W; i++) v += (x[xo + i] - m) ** 2;
  v = 1 / Math.sqrt(v / W + 1e-5); for (let i = 0; i < W; i++) y[i] = (x[xo + i] - m) * v * g[i] + b[i];
}

/** Turn the world so that the person stands at 0 and walks along +x, 10 frames in. */
function view(person, robot) {
  const L = HISTORY - 1, now = person[L], back = person[L - 5]; let dx = now[0] - back[0], dy = now[1] - back[1];
  if (Math.hypot(dx, dy) < .05) { dx = robot[L][0] - now[0]; dy = robot[L][1] - now[1] }
  const n = Math.hypot(dx, dy) || 1, c = dx / n, s = dy / n;
  return { c, s, into: ([x, y]) => { x -= now[0]; y -= now[1]; return [c * x + s * y, c * y - s * x] }, outof: (x, y) => [now[0] + c * x - s * y, now[1] + s * x + c * y] };
}

export class Mind {
  /** info: this model's entry in minds.json. bytes: its weights file. */
  constructor(info, bytes) {
    const all = new Float32Array(bytes); let at = 0; this.w = {}; this.usePlan = info.use_plan; this.remembers = !!info.remembers; this.before = 0;
    for (const [name, size] of info.parts) { this.w[name] = all.subarray(at, at + size); at += size }
    // Rows padded to a multiple of 4, so that linear() can take four at a time.
    for (const [n, i] of [['robot_in.0', 6], ['person_in.0', 73]]) {
      const w = this.w[n + '.weight'], o = w.length / i, p = Math.ceil(i / 4) * 4, q = new Float32Array(o * p);
      for (let r = 0; r < o; r++) q.set(w.subarray(r * i, r * i + i), r * p); this.w[n + '.weight'] = q;
    }
    const n = LAYERS * MOST * W; this.K = new Float32Array(n); this.V = new Float32Array(n);
    this.a = new Float32Array(W); this.q = new Float32Array(W); this.r = new Float32Array(W); this.f = new Float32Array(FF); this.h = new Float32Array(128); this.o = new Float32Array(W);
  }
  small(name, x, y) { const w = this.w, h = this.h; linear(w[name + '.0.weight'], w[name + '.0.bias'], x, 0, x.length, h, 0, 128); for (let i = 0; i < 128; i++) h[i] = gelu(h[i]); linear(w[name + '.2.weight'], w[name + '.2.bias'], h, 0, 128, y, 0, W) }
  /** Layer l, first half: what token x asks for (q), and what it offers to the others (K and V, in its place). */
  offer(l, x, place, q) {
    const { w, a } = this, n = `net.layers.${l}.`, at = (l * MOST + place) * W, P = w[n + 'self_attn.in_proj_weight'], B = w[n + 'self_attn.in_proj_bias'];
    norm(w[n + 'norm1.weight'], w[n + 'norm1.bias'], x, 0, a);
    linear(P, B, a, 0, W, q, 0, W); linear(P.subarray(W * W), B.subarray(W), a, 0, W, this.K, at, W); linear(P.subarray(2 * W * W), B.subarray(2 * W), a, 0, W, this.V, at, W);
  }
  /** Layer l, second half: x listens to the first `upto` places, then thinks. */
  listen(l, x, upto, q) {
    const { w, K, V, a, r, f } = this, n = `net.layers.${l}.`, base = l * MOST * W, t = upto - 1;
    r.fill(0);
    for (let h = 0; h < HEADS; h++) {
      const z = h * D; let sum = 0, top = -1e9; const s = this.s ??= new Float64Array(MOST);
      for (let u = 0; u <= t; u++) { let d = 0; const k = base + u * W + z; for (let i = 0; i < D; i++) d += q[z + i] * K[k + i]; s[u] = d / Math.sqrt(D); if (s[u] > top) top = s[u] }
      for (let u = 0; u <= t; u++) sum += s[u] = Math.exp(s[u] - top);
      for (let u = 0; u <= t; u++) { const p = s[u] / sum, k = base + u * W + z; for (let i = 0; i < D; i++) r[z + i] += p * V[k + i] }
    }
    linear(w[n + 'self_attn.out_proj.weight'], w[n + 'self_attn.out_proj.bias'], r, 0, W, a, 0, W); for (let i = 0; i < W; i++) x[i] += a[i];
    norm(w[n + 'norm2.weight'], w[n + 'norm2.bias'], x, 0, a);
    linear(w[n + 'linear1.weight'], w[n + 'linear1.bias'], a, 0, W, f, 0, FF); for (let i = 0; i < FF; i++) f[i] = gelu(f[i]);
    linear(w[n + 'linear2.weight'], w[n + 'linear2.bias'], f, 0, FF, a, 0, W); for (let i = 0; i < W; i++) x[i] += a[i];
  }
  /** One frame through the transformer. Earlier frames are remembered in K and V, later ones are never seen. */
  token(x, t) {
    const { w, a, q, o } = this, place = this.before + t;
    for (let l = 0; l < LAYERS; l++) { this.offer(l, x, place, q); this.listen(l, x, place + 1, q) }
    norm(w['out.0.weight'], w['out.0.bias'], x, 0, a); linear(w['out.1.weight'], w['out.1.bias'], a, 0, W, o, 0, 2);
  }
  /** Put earlier meetings in front of today. They may all look at each other, but never at today. */
  recall(meetings) {
    this.before = 0; if (!this.remembers) return;
    const { w } = this, all = [Float32Array.from(w.always_there)];
    for (const { person, head, robot } of meetings) {
      const { c, s, into } = view(person, robot), R = person.map(into), B = robot.map(into), L = HISTORY - 1, go = [0, 1].map(i => (R[L][i] - R[L - 3][i]) / (3 * DT)), each = 79, x = new Float32Array(CHUNK * each);
      for (let t = 0; t < MEETING; t++) {
        const at = t % CHUNK * each, p = R[t], v = t ? R[t - 1] : p, b = B[t], e = t ? B[t - 1] : b, k = (t - L) * DT;
        x.set([p[0] - go[0] * k, p[1] - go[1] * k, (p[0] - v[0]) / DT, (p[1] - v[1]) / DT, b[0] / 3, b[1] / 3, (b[0] - e[0]) / DT, (b[1] - e[1]) / DT, (b[0] - p[0]) / 2, (b[1] - p[1]) / 2], at);
        this.face(x, at + 10, head[t], c, s);
        if (t % CHUNK === CHUNK - 1) { const tok = new Float32Array(W), j = (t + 1) / CHUNK - 1; this.small('meeting_in', x, tok); for (let i = 0; i < W; i++) tok[i] += w.meeting_time[j * W + i]; all.push(tok) }
      }
    }
    for (let l = 0; l < LAYERS; l++) { const qs = all.map((x, u) => { const q = new Float32Array(W); this.offer(l, x, u, q); return q }); all.forEach((x, u) => this.listen(l, x, all.length, qs[u])) }
    this.before = all.length;
  }
  /** Where the head is and which way the face points, as the model wants it. The other joints stay 0. */
  face(x, at, [hx, hy, hz, yaw], c, s) {
    const { mean_body: mean, scale_body: scale } = this.w, put = (j, a, b, z) => [c * a + s * b, c * b - s * a, z].forEach((e, m) => x[at + 3 * j + m] = (e - mean[3 * j + m]) / scale[3 * j + m]);
    put(15, hx, hy, hz); put(22, hx + .12 * Math.cos(yaw), hy + .12 * Math.sin(yaw), hz);
  }
  /** Look at the last second. person, robot: 10 [x, y]. head: 10 [x, y, z, yaw], relative to the floor under them.
   *  meetings: up to three earlier ones with this person, each { person, head, robot } with 40 frames. */
  watch(person, head, robot, meetings = []) {
    this.recall(meetings); const L = HISTORY - 1, { c, s, into, outof } = view(person, robot); this.into = into; this.outof = outof;
    const R = person.map(this.into), B = robot.map(this.into), w = this.w;
    this.go = [(R[L][0] - R[L - 3][0]) / (3 * DT), (R[L][1] - R[L - 3][1]) / (3 * DT)]; this.last = B[L]; this.seen = [];
    for (let t = 0; t < HISTORY; t++) {
      const x = new Float32Array(76), p = R[t], v = t ? R[t - 1] : p, tok = new Float32Array(W), rt = new Float32Array(W);
      x[0] = p[0]; x[1] = p[1]; x[2] = (p[0] - v[0]) / DT; x[3] = (p[1] - v[1]) / DT;
      this.face(x, 4, head[t], c, s);
      this.small('person_in', x, tok); this.robot(B[t], t ? B[t - 1] : B[t], p, rt);
      for (let i = 0; i < W; i++) tok[i] += rt[i] + w.time[t * W + i]; this.seen.push(tok);
    }
  }
  robot(b, before, p, out) { const x = this.x ??= new Float32Array(8); x[0] = b[0] / 3; x[1] = b[1] / 3; x[2] = (b[0] - before[0]) / DT; x[3] = (b[1] - before[1]) / DT; x[4] = (b[0] - p[0]) / 2; x[5] = (b[1] - p[1]) / 2; this.small('robot_in', x, out) }
  /** What this person does for each robot path, with one roll of the dice. paths: [[x, y] x 30]. Returns the same shape. */
  imagine(paths, dice) {
    const w = this.w, z = new Float32Array(W), tok = new Float32Array(W), rt = new Float32Array(W);
    linear(w['noise_in.weight'], w['noise_in.bias'], dice, 0, NOISE, z, 0, W);
    for (let t = 0; t < HISTORY; t++) { for (let i = 0; i < W; i++) tok[i] = this.seen[t][i] + z[i]; this.token(tok, t) }
    const one = path => {
      let before = this.last, x = 0, y = 0; const out = [];
      for (let t = 0; t < FUTURE; t++) {
        const b = this.into(path[t]), k = (t + 1) * DT;
        if (this.usePlan) this.robot(b, before, [this.go[0] * k, this.go[1] * k], rt); else rt.set(w.robot_unknown);
        before = b; const at = (HISTORY + t) * W; for (let i = 0; i < W; i++) tok[i] = w.person_unknown[i] + rt[i] + w.time[at + i] + z[i];
        this.token(tok, HISTORY + t); x += (this.go[0] + this.o[0]) * DT; y += (this.go[1] + this.o[1]) * DT; out.push(this.outof(x, y));
      }
      return out;
    };
    if (this.usePlan) return paths.map(one); const same = one(paths[0]); return paths.map(() => same);
  }
}

/** Where the robot goes. actions: 6 [speed, turn rate], half a second each. Returns 30 [x, y, yaw, speed]. */
export function roll(r, actions) {
  let { x, y, yaw, speed } = r; const out = [];
  for (let t = 0; t < FUTURE; t++) { const [v, w] = actions[t * KNOTS / FUTURE | 0]; speed += Math.max(-.2, Math.min(.2, v - speed)); yaw += w * DT; x += speed * DT * Math.cos(yaw); y += speed * DT * Math.sin(yaw); out.push([x, y, yaw, speed]) }
  return out;
}
/** How bad a path is, in metres of progress. futures: what the person does, once per roll of the dice. */
export function cost(path, futures, goal) {
  const left = []; let there = FUTURE; path.forEach((p, t) => { const d = Math.hypot(p[0] - goal[0], p[1] - goal[1]); if (d < .5 && there === FUTURE) there = t; left.push(t >= there ? 0 : d) });
  let c = left[FUTURE - 1] + .2 * left.reduce((a, b) => a + b) / FUTURE;
  for (const f of futures) { let hit = 0, near = 0; for (let t = 0; t < there; t++) { const g = Math.hypot(f[t][0] - path[t][0], f[t][1] - path[t][1]); if (g < TOUCH + .1) hit = 1; near += Math.min(1, Math.max(0, (TOUCH + .5 - g) / .5)) ** 2 * DT } c += (10 * hit + near) / futures.length }
  return c;
}
export const normal = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
/** Try many robot paths, imagine the person for each, keep the best, repeat. guess(paths) promises one list of futures per path. */
export async function plan(robot, goal, guess, start, tries = 20, rounds = 2, keep = 5) {
  const wrap = a => Math.atan2(Math.sin(a), Math.cos(a)), clip = (v, a, b) => Math.min(b, Math.max(a, v));
  const straight = [...Array(KNOTS)].map((_, k) => [TOP_SPEED, k ? 0 : clip(wrap(Math.atan2(goal[1] - robot.y, goal[0] - robot.x) - robot.yaw) / .5, -TOP_TURN, TOP_TURN)]);
  let middle = start || straight, spread = middle.map(() => [.5, .8]), best = { price: Infinity, actions: middle };
  for (let r = 0; r < rounds; r++) {
    const acts = [...Array(tries)].map((_, i) => i === 0 ? best.actions : i === 1 ? straight : i === 2 ? straight.map(() => [0, 0]) : middle.map((m, k) => [clip(m[0] + spread[k][0] * normal(), 0, TOP_SPEED), clip(m[1] + spread[k][1] * normal(), -TOP_TURN, TOP_TURN)]));
    const paths = acts.map(a => roll(robot, a)), futures = await guess(paths);
    const order = acts.map((actions, i) => ({ actions, path: paths[i], futures: futures[i], price: cost(paths[i], futures[i], goal) })).sort((a, b) => a.price - b.price);
    if (order[0].price < best.price) best = order[0];
    const top = order.slice(0, keep).map(o => o.actions);
    middle = straight.map((_, k) => [0, 1].map(j => top.reduce((s, a) => s + a[k][j], 0) / keep));
    spread = straight.map((_, k) => [0, 1].map(j => Math.sqrt(top.reduce((s, a) => s + (a[k][j] - middle[k][j]) ** 2, 0) / keep) + .05));
  }
  return best;
}
