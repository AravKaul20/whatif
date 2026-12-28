// The drawing kit: solid and outline figures on a floor of crosses, in black and white. Usage is in references/animation.md.
window.Kit = (() => {
const { PI, sin, cos, abs, min, max, hypot, atan2, sqrt, round, floor } = Math;
const $ = (s, el = document) => el.querySelector(s), $$ = (s, el = document) => [...el.querySelectorAll(s)];
const still = matchMedia('(prefers-reduced-motion: reduce)');
const here = document.currentScript?.src.replace(/[^/]*$/, '') || '';
const clamp = (v, a, b) => max(a, min(b, v)), mix = (a, b, t) => a + (b - a) * t;
const soft = (a, b, v) => { const u = clamp((v - a) / (b - a), 0, 1); return u * u * (3 - 2 * u) };   // 0 before a, 1 after b, eased between
const random = seed => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296 };   // the same numbers every time, so a video can be made again

// ---- 3D ----
const mul = (A, B) => { const o = []; for (let r = 0; r < 9; r += 3) for (let c = 0; c < 3; c++) o.push(A[r] * B[c] + A[r + 1] * B[c + 3] + A[r + 2] * B[c + 6]); return o };
const spin = (axis, a) => { const c = cos(a), s = sin(a); return axis == 0 ? [1, 0, 0, 0, c, -s, 0, s, c] : axis == 1 ? [c, 0, s, 0, 1, 0, -s, 0, c] : [c, -s, 0, s, c, 0, 0, 0, 1] };
const turned = ([w, x, y, z]) => [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)];
const on = ({ R, P }, x, y, z) => [P[0] + R[0] * x + R[1] * y + R[2] * z, P[1] + R[3] * x + R[4] * y + R[5] * z, P[2] + R[6] * x + R[7] * y + R[8] * z];
// A camera. at: the point it looks at, az: the way it faces, el: how far above the floor, both in degrees, dist: metres away. see(x, y, z) gives [across, down, distance].
const lens = ({ at, az, el, dist, F, cx, cy }) => {
  const a = az * PI / 180, e = el * PI / 180, f = [cos(a) * cos(e), sin(a) * cos(e), -sin(e)], r = [sin(a), -cos(a), 0], u = [r[1] * f[2], -r[0] * f[2], r[0] * f[1] - r[1] * f[0]], p = at.map((v, i) => v - f[i] * dist);
  const see = (x, y, h = 0) => { const q = [x - p[0], y - p[1], h - p[2]], z = q[0] * f[0] + q[1] * f[1] + q[2] * f[2]; return [cx + F * (q[0] * r[0] + q[1] * r[1]) / z, cy - F * (q[0] * u[0] + q[1] * u[1] + q[2] * u[2]) / z, z] };
  return Object.assign(see, { p, f, r, u, F, cx, cy, dist });
};
// Zooms and centres that camera so every point lands inside the box [left, top, right, bottom]. low: stand on the bottom edge.
const aim = (cam, points, [l, t, r, b], low) => {
  const see = lens({ ...cam, F: 1, cx: 0, cy: 0 }), q = points.map(p => see(...p)), X = q.map(p => p[0]), Y = q.map(p => p[1]), x0 = min(...X), x1 = max(...X), y0 = min(...Y), y1 = max(...Y), F = max(1, min((r - l) / (x1 - x0), (b - t) / (y1 - y0)));
  return lens({ ...cam, F, cx: (l + r) / 2 - F * (x0 + x1) / 2, cy: low ? b - F * y1 : (t + b) / 2 - F * (y0 + y1) / 2 });
};
const hull = P => {
  P.sort((a, b) => a[0] - b[0] || a[1] - b[1]); const h = [], cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  for (const p of P) { while (h.length > 1 && cross(h.at(-2), h.at(-1), p) <= 0) h.pop(); h.push(p) } const l = h.length + 1;
  for (let i = P.length - 2; i >= 0; i--) { while (h.length >= l && cross(h.at(-2), h.at(-1), P[i]) <= 0) h.pop(); h.push(P[i]) } h.pop(); return h;
};
const trace = (path, P, open) => { P.forEach((p, i) => i ? path.lineTo(p[0], p[1]) : path.moveTo(p[0], p[1])); if (!open) path.closePath(); return path };

// ---- Bodies: rigid parts (position P in metres, turn R) made of convex pieces h (millimetres), drawn from the back limb to the front one ----
const paintBody = (parts, limbs, g, see, ink, paper, hollow, w) => {
  const { p: eye, f, r, u, F, cx, cy } = see, L = limbs.map(ids => {
    const path = new Path2D; let far = 0, c = 0;
    for (const i of ids) {
      const { R, P: o, h: pieces } = parts[i], e = [o[0] - eye[0], o[1] - eye[1], o[2] - eye[2]], row = (v, s) => [(v[0] * R[0] + v[1] * R[3] + v[2] * R[6]) * s / 1000, (v[0] * R[1] + v[1] * R[4] + v[2] * R[7]) * s / 1000, (v[0] * R[2] + v[1] * R[5] + v[2] * R[8]) * s / 1000, (v[0] * e[0] + v[1] * e[1] + v[2] * e[2]) * s];
      const [a0, a1, a2, a3] = row(r, F), [b0, b1, b2, b3] = row(u, -F), [c0, c1, c2, c3] = row(f, 1);
      for (const h of pieces) { const P = []; for (let k = 0; k < h.length; k += 3) { const x = h[k], y = h[k + 1], q = h[k + 2], z = c0 * x + c1 * y + c2 * q + c3; P.push([cx + (a0 * x + a1 * y + a2 * q + a3) / z, cy + (b0 * x + b1 * y + b2 * q + b3) / z]); far += z; c++ } trace(path, hull(P)) }
    }
    return { path, z: far / c };
  }).sort((a, b) => b.z - a.z);
  const all = new Path2D; for (const l of L) all.addPath(l.path); g.lineJoin = 'bevel'; g.strokeStyle = paper; g.lineWidth = (hollow ? 9 : 7) * w; g.stroke(all); if (hollow) { g.strokeStyle = ink; g.lineWidth = 5 * w; g.stroke(all) }
  g.strokeStyle = hollow ? ink : paper; g.fillStyle = hollow ? paper : ink; g.lineWidth = 2.6 * w; for (const l of L) { g.stroke(l.path); g.fill(l.path) }
};
const stem = file => file.replace(/^.*\//, '').replace(/\.js$/, '');
const files = {}, load = file => files[file] ||= new Promise((ok, no) => {   // 'go2' is one of the kit's own files. 'wave.js' is a file next to the page
  const name = stem(file), own = file == name; if (window.SCENES?.[name]) return ok(window.SCENES[name]);
  const s = document.createElement('script'); s.src = own ? here + name + '.js' : file; s.onload = () => window.SCENES?.[name] ? ok(window.SCENES[name]) : no(Error(file + ' was made under another name. Make it again instead of renaming it')); s.onerror = () => no(Error('missing ' + file)); document.head.append(s);
});
const outline = (parts, limbs) => parts.flatMap(p => p.h.flatMap(h => { const o = []; for (let k = 0; k < h.length; k += h.length > 90 ? 9 : 3) o.push(on(p, h[k] / 1000, h[k + 1] / 1000, h[k + 2] / 1000)); return o }));

const lowest = (parts, limbs) => limbs.map(ids => { let low = [0, 0, 1e9]; for (const i of ids) for (const h of parts[i].h) for (let k = 0; k < h.length; k += 3) { const q = on(parts[i], h[k] / 1000, h[k + 1] / 1000, h[k + 2] / 1000); if (q[2] < low[2]) low = q } return low });

// Unitree's G1, 1.3 m tall. It faces +x at yaw 0, and +y is its left.
const LIMBS = [[0], [1, 2, 3], [4], [5, 6], [7, 8, 9], [10], [11, 12], [13, 14, 15], [16, 17, 18], [19, 20], [21, 22], [23, 24, 25], [26, 27], [28, 29]], LEG = ['hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll'];
const humanoid = (more = []) => Promise.all([load('humanoid'), load('falls'), ...more.map(load)]).then(([{ b, gait, stride }, own, ...extra]) => {   // more: clips made with scripts/fall.py
  const falls = { ...own, ...Object.fromEntries(more.map((f, i) => [stem(f), extra[i]])) };
  const n = gait.length, rest = gait[0].map((_, k) => gait.reduce((s, r) => s + r[k], 0) / n), parts = b.map(({ q, ...o }) => ({ ...o, q: turned(q) }));
  const set = (P, R, J) => { parts[0].P = P; parts[0].R = R; for (let i = 1; i < parts.length; i++) { const q = parts[i], p = parts[q.p]; q.P = on(p, ...q.o); q.R = mul(mul(p.R, q.q), spin(q.a, (Array.isArray(J) ? J[i - 1] : J[q.j]) || 0)) } };
  const me = {
    stride, falls: Object.fromEntries(Object.entries(falls).map(([k, f]) => [k, { start: f.start, end: f.start + (f.q.length - 1) / f.rate, to: f.to, walked: f.walked, speed: f.speed }])),
    // walked: metres covered so far (keep it equal to the distance the body moves, or the feet slide). go: 0 standing to 1 walking. push: arms held out in front.
    walk(x, y, yaw, walked, { go = 1, push = 0 } = {}) {
      const f = ((walked / stride) % 1 + 1) % 1 * n, i = floor(f) % n, u = f - floor(f), r = rest.map((v, k) => mix(v, mix(gait[i][k], gait[(i + 1) % n][k], u), go) / 1000), J = {};
      ['left', 'right'].forEach((side, k) => {
        const q = r.slice(6 + 6 * k, 12 + 6 * k), swing = q[0] + .25; LEG.forEach((name, j) => J[side + '_' + name] = q[j]);
        J[side + '_shoulder_pitch'] = mix(.18 - .7 * swing, .12, push); J[side + '_shoulder_roll'] = mix(.16, .02, push) * (k ? -1 : 1); J[side + '_elbow'] = mix(.75 - .35 * swing, -.12, push);
      });
      set([x + r[0] * cos(yaw) - r[1] * sin(yaw), y + r[0] * sin(yaw) + r[1] * cos(yaw), r[2]], mul(mul(spin(2, yaw + r[3]), spin(1, r[4])), spin(0, r[5])), J); return me;
    },
    // A simulated fall. The shove lands at t = 0, at (x, y); before that it walks. Clips and lengths are in `falls`.
    fall(clip, t, { x = 0, y = 0, yaw = 0 } = {}) {
      const { q, start, rate } = falls[clip], f = clamp((t - start) * rate, 0, q.length - 1), i = min(q.length - 2, floor(f)), v = q[i].map((a, k) => mix(a, q[i + 1][k], f - i) / 1000), l = hypot(v[3], v[4], v[5], v[6]);
      set([x + v[0] * cos(yaw) - v[1] * sin(yaw), y + v[0] * sin(yaw) + v[1] * cos(yaw), v[2]], mul(spin(2, yaw), turned(v.slice(3, 7).map(a => a / l))), v.slice(7)); return me;
    },
    // The walk that shove interrupted, carried on as if nothing had happened. Drawn hollow, it shows the plan next to the fall.
    unhurt(clip, t, { x = 0, y = 0, yaw = 0 } = {}) { const f = falls[clip], d = f.speed * t; return me.walk(x + d * cos(yaw), y + d * sin(yaw), yaw, f.walked + d) },
    // Any recorded pose: MuJoCo's qpos for the 29-joint G1 (x y z, w x y z, then 29 joint angles)
    qpos(q) { set(q.slice(0, 3), turned(q.slice(3, 7)), q.slice(7)); return me },
    points: () => outline(parts), low: () => lowest(parts, LIMBS), draw: (...a) => paintBody(parts, LIMBS, ...a),
  };
  return me.walk(0, 0, 0, 0, { go: 0 });
});

// Unitree's Go2, trotting. It faces +x at yaw 0.
const dog = () => load('go2').then(({ b }) => {
  const CYCLE = .62, LEG = .213, parts = [...b[0].h.map(h => ({ h })), ...b.slice(1)], first = b[0].h.length;
  const me = {
    CYCLE,
    // steps: trot cycles so far (metres walked / (CYCLE * go)). go: length of stride. low: crouching. nod: tilt of the body.
    trot(x, y, yaw, steps, { go = 1, low = 0, nod = 0 } = {}) {
      const tall = mix(.3, .17, low) + .007 * go * cos(4 * PI * steps), R = mul(spin(2, yaw), spin(1, nod)); for (let i = 0; i < first; i++) { parts[i].P = [x, y, tall]; parts[i].R = R }
      for (let leg = 0; leg < 4; leg++) {
        const [hip, thigh, calf] = parts.slice(first + leg * 3, first + leg * 3 + 3), f = ((steps + (leg == 1 || leg == 2 ? .5 : 0)) % 1 + 1) % 1, r = CYCLE / 4 * go, s = f * 2 - 1;
        const fx = hip.o[0] + (f < .5 ? mix(r, -r, f * 2) : mix(-r, r, s * s * (3 - 2 * s))), fz = .022 - tall + (f < .5 ? 0 : .08 * min(1, go * 1.4) * sin(PI * s));
        const dx = fx * cos(nod) - fz * sin(nod) - hip.o[0], dz = fx * sin(nod) + fz * cos(nod), knee = Math.acos(clamp((dx * dx + dz * dz) / (2 * LEG * LEG) - 1, -1, 1));
        hip.P = on(parts[0], ...hip.o); hip.R = R; thigh.P = on(hip, ...thigh.o); thigh.R = mul(R, spin(1, atan2(-dx, -dz) + knee / 2)); calf.P = on(thigh, ...calf.o); calf.R = mul(thigh.R, spin(1, -knee));
      } return me;
    },
    points: () => outline(parts), low: () => lowest(parts, parts.map((_, i) => [i])), draw: (...a) => paintBody(parts, parts.map((_, i) => [i]), ...a),
  };
  return me.trot(0, 0, 0, 0, { go: 0 });
});

// A quadcopter, size metres across, seen from far away: draw it larger than life so it reads.
const drone = (size = .6) => {
  const u = size * 1000, disc = (x, y, r, z, d) => Array.from({ length: 24 }, (_, k) => [x + r * cos(k * PI / 6), y + r * sin(k * PI / 6), k < 12 ? z : z + d]).flat(), bar = a => [-.44, .44].flatMap(l => [-.03, .03].flatMap(w => [0, .05].flatMap(z => [l * cos(a) - w * sin(a), l * sin(a) + w * cos(a), z])));
  const mm = h => h.map(v => v * u), parts = [{ h: [mm(bar(PI / 4)), mm(bar(-PI / 4))] }, { h: [mm(disc(0, 0, .14, -.05, .13))] }, ...[[1, 1], [1, -1], [-1, 1], [-1, -1]].map(([a, b]) => ({ h: [mm(disc(a * .31, b * .31, .19, .06, .02))] }))];
  const me = { at(x, y, z, { yaw = 0, tilt = 0, roll = 0 } = {}) { const R = mul(mul(spin(2, yaw), spin(1, tilt)), spin(0, roll)); for (const p of parts) { p.P = [x, y, z]; p.R = R } return me }, points: () => outline(parts), draw: (...a) => paintBody(parts, parts.map((_, i) => [i]), ...a) };
  return me.at(0, 0, 0);
};

// Any robot or object made with scripts/robot.py. pose({ x, y, z, yaw, tilt, roll, joints: { name: angle } }), or its recorded motion with play(t).
const robot = file => load(file).then(({ b, z: tall = 0, motion }) => {
  const parts = b.map(({ q, ...o }) => ({ ...o, q: turned(q) })), limbs = Object.values(parts.reduce((o, p, i) => { (o[p.limb ?? i] ||= []).push(i); return o }, {})).map(ids => ids.filter(i => parts[i].h.length)).filter(ids => ids.length);
  const set = (P, R, J) => { for (let i = 0; i < parts.length; i++) { const q = parts[i], p = q.p < 0 ? { P, R } : parts[q.p], o = q.p < 0 ? [0, 0, 0] : q.o, turn = q.p < 0 ? R : mul(p.R, q.q), v = J[q.j] ?? q.at ?? 0; q.P = on(p, ...o); q.R = turn; if (q.s) q.P = on({ R: turn, P: q.P }, ...q.s.map(a => a * v)); else if (q.a) q.R = mul(turn, around(q.a, v)) } };
  const me = {
    joints: Object.fromEntries(parts.filter(p => p.j).map(p => [p.j, p.at ?? 0])), length: motion ? (motion.q.length - 1) / motion.rate : 0,
    pose({ x = 0, y = 0, z = tall, yaw = 0, tilt = 0, roll = 0, joints = {} } = {}) { set([x, y, z], mul(mul(spin(2, yaw), spin(1, tilt)), spin(0, roll)), joints); return me },
    play(t, { x = 0, y = 0, yaw = 0 } = {}) {
      const { q, rate, names } = motion, f = clamp(t * rate, 0, q.length - 1), i = min(max(0, q.length - 2), floor(f)), v = q[i].map((a, k) => mix(a, (q[i + 1] || q[i])[k], f - i) / 1000), l = hypot(v[3], v[4], v[5], v[6]);
      set([x + v[0] * cos(yaw) - v[1] * sin(yaw), y + v[0] * sin(yaw) + v[1] * cos(yaw), v[2]], mul(spin(2, yaw), turned(v.slice(3, 7).map(a => a / l))), Object.fromEntries(names.map((n, k) => [n, v[7 + k]]))); return me;
    },
    joint(name, ...out) { const q = parts.find(q => q.j == name); if (!q) throw Error('no joint ' + name + '. There are ' + parts.filter(q => q.j).map(q => q.j).join(', ')); return on(q, ...(out.length ? out : [0, 0, 0])) },   // where a joint is now, or a point fixed to the part it moves
    points: () => outline(parts), low: () => lowest(parts, limbs), draw: (...a) => paintBody(parts, limbs, ...a),
  };
  return motion ? me.play(0) : me.pose();
});
const around = ([x, y, z], a) => { const c = cos(a), s = sin(a), d = 1 - c; return [c + x * x * d, x * y * d - z * s, x * z * d + y * s, y * x * d + z * s, c + y * y * d, y * z * d - x * s, z * x * d - y * s, z * y * d + x * s, c + z * z * d] };

// A person traced with scripts/person.py. They were drawn for one camera, so give the scene person.cam. at(t) picks the moment, and { x, y } moves them.
const LETTERS = Array.from({ length: 95 }, (_, i) => String.fromCharCode(32 + i)).filter(c => c != '"' && c != '\\'), NUM = Object.fromEntries(LETTERS.map((c, i) => [c, i]));
const strokes = text => {                                     // [silhouette, inner lines], each a list of closed shapes
  const out = [[], []]; let i = 0, l = 0, x = 0, y = 0, now = null; const step = () => { const c = NUM[text[i++]]; if (c < 89) return c - 44; const v = NUM[text[i]] * 89 + NUM[text[i + 1]] - 4000; i += 2; return v };
  while (i < text.length && l < 2) { const c = NUM[text[i]]; if (c == 90) { now = null; i++ } else if (c == 91) { l++; i++ } else { x += step(); y += step(); if (!now) out[l].push(now = []); now.push([x, y]) } } return out;
};
const person = file => load(file).then(d => {
  const text = d.q.split(LETTERS[92]), shapes = [], read = i => shapes[i] ||= strokes(text[i]); let now = 0, spot = [0, 0];
  const cam = { ...d.cam }, own = lens({ ...cam, F: d.unit, cx: 0, cy: 0 }), base = cam.at;
  const me = {
    cam, length: (text.length - 1) / d.rate, joints: d.names,
    at(t, { x = 0, y = 0 } = {}) { now = clamp(round(t * d.rate), 0, text.length - 1); spot = [x, y]; return me },
    joint(name) { const k = d.names.indexOf(name) * 3; if (k < 0) throw Error('no joint ' + name + '. There are ' + d.names.join(', ')); return [d.joints[now][k] / 1000 + spot[0], d.joints[now][k + 1] / 1000 + spot[1], d.joints[now][k + 2] / 1000] },
    points() { const s = cam.dist / d.unit, { r, u } = own, all = read(now)[0].flat(), xs = all.map(q => q[0]), ys = all.map(q => q[1]); return [[min(...xs), min(...ys)], [max(...xs), min(...ys)], [min(...xs), max(...ys)], [max(...xs), max(...ys)]].map(([a, b]) => base.map((c, k) => c + r[k] * a * s - u[k] * b * s + (spot[k] || 0))) },
    draw(g, see, ink, paper, hollow, w) {
      const [ox, oy, z] = see(base[0] + spot[0], base[1] + spot[1], base[2]), k = see.F / z * cam.dist / d.unit, path = layer => layer.reduce((P, q) => trace(P, q.map(([a, b]) => [ox + a * k, oy + b * k])), new Path2D), [body, lines] = read(now).map(path);
      g.lineJoin = 'round'; g.strokeStyle = paper; g.lineWidth = (hollow ? 10 : 7) * w; g.stroke(body); if (hollow) { g.strokeStyle = ink; g.lineWidth = 5.4 * w; g.stroke(body) } g.fillStyle = hollow ? paper : ink; g.fill(body, 'evenodd'); g.fillStyle = hollow ? ink : paper; g.fill(lines, 'evenodd');
    },
  };
  return me;
});

// ---- A pen for one canvas ----
const FONT = 'Akt, sans-serif';
const pen = canvas => {
  const g = canvas.getContext('2d'), p = {
    canvas, g, w: 0, h: 0, d: 0, see: null, weight: 1, keep: [], ink: '#000', paper: '#fff',
    clear() {
      const d = density(); if (d !== p.d) { p.d = d; canvas.width = round(p.w * d); canvas.height = round(p.h * d) } g.setTransform(d, 0, 0, d, 0, 0);
      const s = getComputedStyle(canvas); p.ink = s.getPropertyValue('--ink').trim() || '#000'; p.paper = s.getPropertyValue('--paper').trim() || '#fff'; g.fillStyle = p.paper; g.fillRect(0, 0, p.w, p.h); return p;
    },
    // Points the camera. fit: points that must stay in view. box: where they may go, in pixels.
    look(cam, fit, box, low = true) { p.see = aim(cam, fit, box, low); p.weight = clamp(p.see.F / cam.dist / 210, .42, 1.6); return p },
    // The floor: small crosses that get closer together as they go away. Nothing is drawn under the words (p.keep).
    floor([x0, x1, y0, y1] = [-9, 9, -9, 9], { gap = .6, arm = .055, far = 14 } = {}) {
      if (window.__bare) return p;                              // a check asks for the figures without the floor
      const path = new Path2D; for (let i = floor(x0 / gap); i <= x1 / gap; i++) for (let j = floor(y0 / gap); j <= y1 / gap; j++) {
        const x = (i + (j & 1) / 2) * gap, y = j * gap, c = p.see(x, y); if (c[2] < arm * 18 || c[2] > far || c[0] < -20 || c[0] > p.w + 20 || c[1] > p.h + 20 || p.keep.some(b => c[0] > b[0] && c[0] < b[2] && c[1] > b[1] && c[1] < b[3])) continue;
        trace(path, [p.see(x - arm, y), p.see(x + arm, y)], true); trace(path, [p.see(x, y - arm), p.see(x, y + arm)], true);
      } g.strokeStyle = p.ink; g.lineWidth = clamp(1.8 * p.weight, 1, 2.4); g.stroke(path); return p;
    },
    // A path through 3D points. width is in pixels at normal size; halo leaves a gap around it where it crosses something.
    line(points, { width = 2.4, halo = 0, close = false, fill = false } = {}) {
      if (points.length < 2) return p; const path = trace(new Path2D, points.map(q => p.see(...q)), !close); g.lineJoin = 'round'; g.lineCap = 'butt';
      if (halo) { g.strokeStyle = p.paper; g.lineWidth = (width + halo * 2) * p.weight; g.stroke(path) } if (fill) { g.fillStyle = fill == 'paper' ? p.paper : p.ink; g.fill(path) } g.strokeStyle = p.ink; g.lineWidth = width * p.weight; if (width) g.stroke(path); return p;
    },
    mark(point, size = 9) { const c = p.see(...point), s = size * p.weight; g.fillStyle = p.ink; g.fillRect(c[0] - s / 2, c[1] - s / 2, s, s); return p },   // a square data point
    box([x0, y0, x1, y1, z0, z1]) {                             // black in front, white on its other sides
      const [ex, ey, ez] = p.see.p, face = (P, solid) => p.line(P, { width: 2.6, close: true, fill: solid ? 'ink' : 'paper' }); const { ink } = p;
      const X = x => [[x, y0, z0], [x, y1, z0], [x, y1, z1], [x, y0, z1]], Y = y => [[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]];
      if (ex < x0) face(X(x0)); if (ex > x1) face(X(x1)); if (ey < y0) face(Y(y0), true); if (ey > y1) face(Y(y1), true); if (ez > z1) face([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]); p.ink = ink; return p;
    },
    // Solid is what happened. hollow is what was imagined, planned or predicted.
    pan: point => clamp(p.see(...point)[0] / p.w * 2 - 1, -1, 1),
    body(b, { hollow = false } = {}) { b.draw(g, p.see, p.ink, p.paper, hollow, p.weight); return p },
    stack(items) { for (const [, f] of items.filter(Boolean).sort((a, b) => p.see(...b[0])[2] - p.see(...a[0])[2])) f(); return p },   // [[[x, y], draw], …] from back to front
    text(words, point, { size = 30, weight = 520 } = {}) {      // a label that sits in the scene, with a gap around it
      const c = p.see(...point), s = clamp(size * p.weight, 18, 36); g.font = `${weight} ${s}px ${FONT}`; const long = g.measureText(words).width, x = clamp(c[0] - long / 2, 16, p.w - long - 16); g.lineJoin = 'round'; g.lineWidth = 10; g.strokeStyle = p.paper; g.strokeText(words, x, c[1]); g.fillStyle = p.ink; g.fillText(words, x, c[1]); return p;
    },
  };
  return p;
};

// ---- Sound ----
// Every moment a part of a body comes down on the floor: [{ t, at: [x, y, z], speed, foot }]. play(t) has to pose the body and give it back, like t => bot.fall('left', t).
const hits = (play, from, to) => {
  const out = [], up = [], was = [], last = [], feet = new Set(play(from).low().map((q, i) => [q[2], i]).filter(q => q[0] < .07).map(q => q[1]));
  for (let k = 0; k <= (to - from) * 60; k++) { const t = from + k / 60; play(t).low().forEach((q, i) => { const z = q[2]; if (z > .035) up[i] = true; else if (z < .016 && up[i] && !(t - last[i] < .14)) { up[i] = false; last[i] = t; out.push({ t, at: [q[0], q[1], 0], speed: max(0, (was[i] - z) * 60), foot: feet.has(i) }) } was[i] = z }) }
  return out;
};
// The same, as sounds: steps, and for a fall one heavy landing at a time with the smaller knocks around it. at: when `from` happens in the scene. pen: for left and right.
const foley = (play, from, to, { at = 0, gain = 1, pen = null, step = 'robot-step', hollow = false } = {}) => {
  const H = hits(play, from, to), big = h => h.speed > .9 && !H.some(o => o != h && abs(o.t - h.t) < .16 && (o.speed > h.speed || o.speed == h.speed && o.t < h.t));
  let down = false; return H.map(h => { const land = big(h) && !(h.foot && h.speed < 1.4); down ||= land && !h.foot; const name = land ? 'land' : h.foot && !down ? step : 'knock'; return [h.t - from + at, name, { gain: gain * clamp(land ? .45 + h.speed / 4 : h.foot ? .5 + h.speed : h.speed / 2.2, .15, 1), pan: pen ? pen.pan(h.at) : 0, hollow }] });
};

// ---- Playing a scene ----
let late = 0, rough = false, moving = false;                 // rough: this device can't keep up, so pictures lose resolution while they move
const density = () => window.__density || min(rough && moving ? 1 : 2, devicePixelRatio || 1);
const loop = (section, draw, first, rest) => {               // runs draw(dt) while it returns true and the section is on screen
  let shown = false, busy = false, last = 0, seen = false, next = 0;
  const run = () => { if (shown && busy && !next) next = requestAnimationFrame(frame); else if (!shown) last = 0 };
  const frame = now => { next = 0; if (!shown || !busy) return; const dt = last ? min(.05, (now - last) / 1000) : .016; if (last) { late = max(0, late + (now - last > 30 ? 1 : -1)); if (late > 12 && !window.__density) rough = true } last = now; moving = true; const more = draw(dt); moving = false; if (!more) { busy = false; last = 0; if (rough) rest?.() } run() };
  new IntersectionObserver(([e]) => { shown = e.isIntersecting; run(); if (!seen && e.intersectionRect.height > min(innerHeight, e.boundingClientRect.height) * .55) { seen = true; first?.() } }, { threshold: [0, .2, .4, .6, .8, 1] }).observe(section);
  return () => { busy = true; run() };
};
const tell = words => { let n = $('#news'); if (!n) { n = document.createElement('p'); n.id = 'news'; n.className = 'hidden'; n.setAttribute('role', 'status'); document.body.append(n) } n.textContent = words };
// One timeline for every canvas in a section, with its range input and button if it has them.
//   needs: things to load first, e.g. { bot: Kit.humanoid() }.   length: seconds.   pause: { second: how long to hold }.   still: the second shown when motion is off.
//   words that change: <p class="says"><span data-at="0">…</span><span data-at="3.2">…</span></p> shows each one from that second on
//   sounds(have, pens): the soundtrack, [[t, 'land', { gain, pan, pitch, long, note, curve, hollow }], ...]. Names: python3 scripts/sound.py --list. pens[0].pan(point) puts a sound where a thing is.
//   place(p, i): point the camera; runs when the size changes.   draw(p, t, i): paint one moment.   end: read out when it finishes.   repeat: start again at the end.
const scene = (section, { needs = {}, length = 6, still: rest = length, pause = {}, repeat = false, place, draw, sounds, end = '' }) => {
  section = typeof section == 'string' ? $(section) : section; const pens = $$('canvas', section).map(pen), says = $$('[data-at]', section), range = $('input[type=range]', section), button = $('.act', section), stops = Object.entries(pause).map(([a, b]) => [+a, b]); let have = null, t = 0, wait = 0, playing = false, begun = false; api.seconds = max(api.seconds, length + stops.reduce((s, [, b]) => s + b, 0)); api.loops ||= repeat;
  api.clock ||= () => t; if (sounds) api.sounds = () => sounds(have, pens).map(([at, name, more = {}]) => ({ at, name, ...more }));
  const speak = () => { const now = says.filter(e => +e.dataset.at <= t + 1e-6).at(-1) || says[0]; for (const e of says) e.style.visibility = e == now ? '' : 'hidden' };
  const paint = () => { if (says.length) speak(); if (have) pens.forEach((p, i) => { if (p.w) draw(p.clear(), t, i, have) }) };
  const wake = loop(section, dt => {
    if (!playing) return false; if (wait > 0) wait -= dt; else { const was = t; t = min(length, t + dt); const stop = stops.find(([a]) => a > was && a <= t); if (stop) { t = stop[0]; wait = stop[1] } }
    if (t >= length) { if (repeat) t = 0; else { playing = false; if (end) tell(end) } } if (range) range.value = t / length * range.max; paint(); return playing;
  }, () => { begun = true; start() }, paint);
  const start = () => { if (!have || !begun) return; if (still.matches) t = rest; else { t = 0; wait = pause[0] || 0; playing = true } if (range) range.value = t / length * range.max; paint(); wake() };
  const resize = () => {
    if (!have) return; const safe = parseFloat(getComputedStyle(section).getPropertyValue('--foot')) || 0; pens.forEach((p, i) => {
      const b = p.canvas.getBoundingClientRect(); p.w = b.width; p.h = b.height; p.d = 0; if (!p.w) return; const near = p.canvas.closest('.side') || section;
      const words = [...$$('.head > *, h3, .from', near), ...(near == section || i == pens.length - 1 || innerWidth >= 1100 ? $$('.controls, .act', section) : [])].filter(e => e.offsetParent && getComputedStyle(e).visibility != 'hidden' && !e.matches('.note')).map(e => e.getBoundingClientRect()).filter(r => r.width && r.bottom > b.top && r.top < b.bottom && r.right > b.left && r.left < b.right);
      p.keep = words.map(r => [r.left - b.left - 24, r.top - b.top - 12, r.right - b.left + 24, r.bottom - b.top + 12]); for (const e of $$('.from', near)) { const r = e.getBoundingClientRect(); p.keep.push([-1e4, r.top - b.top - 12, 1e4, 1e4]) }   // no floor below the credit
      p.top = max(16, ...p.keep.filter(k => k[1] < p.h / 2).map(k => k[3])); p.foot = min(p.h - 24 - (i == pens.length - 1 || pens[i + 1].canvas.getBoundingClientRect().top == b.top ? safe : 0), ...p.keep.filter(k => k[1] >= p.h / 2).map(k => k[1]));   // the free space between the words above and the controls below
      place(p, i, have);
    }); paint();
  };
  for (const p of pens) new ResizeObserver(resize).observe(p.canvas);
  range?.addEventListener('input', () => { playing = false; begun = true; t = range.value / range.max * length; paint() }); button?.addEventListener('click', () => { begun = true; start() });
  const ready = Promise.all([document.fonts.load(`520 20px ${FONT}`), ...Object.entries(needs).map(async ([k, v]) => [k, await v])]).then(([, ...got]) => { have = Object.fromEntries(got); if (still.matches) t = rest; resize(); start() }); api.ready.push(ready);
  return { seek: v => { playing = false; begun = true; t = v; paint() }, play: () => { begun = true; start() }, paint, pens };
};
// Turning a picture by dragging it. A vertical swipe still scrolls the page.
const drag = (canvas, f) => {
  let from = null; const end = () => from = null;
  canvas.addEventListener('pointerdown', e => { if (e.button) return; from = { x: e.clientX, y: e.clientY, live: e.pointerType != 'touch' }; canvas.setPointerCapture(e.pointerId) });
  canvas.addEventListener('pointermove', e => { if (!from) return; const dx = abs(e.clientX - from.x), dy = abs(e.clientY - from.y); if (!(from.live ||= dx > 6 && dx > dy)) return; f(e.clientX - from.x, e.clientY - from.y); from.x = e.clientX; from.y = e.clientY });
  canvas.addEventListener('pointerup', end); canvas.addEventListener('pointercancel', end);
};
// Tooltips for every [data-tip] button: hover, focus and tap. Escape closes.
const tips = () => {
  let cur = null, timer, pinned = false; const later = (f, ms) => { clearTimeout(timer); timer = setTimeout(f, ms) };
  const hide = () => { clearTimeout(timer); cur?.t.hidePopover(); cur = null; pinned = false };
  const place = () => { if (!cur) return; const r = cur.b.getBoundingClientRect(); if (r.bottom < 0 || r.top > innerHeight) return hide(); const t = cur.t, h = t.offsetHeight, box = (cur.b.closest('.head') || cur.b).getBoundingClientRect(), y = box.bottom + 10; t.style.left = clamp(box.left, 20, document.documentElement.clientWidth - t.offsetWidth - 20) + 'px'; t.style.top = max(8, y + h > innerHeight - 8 ? box.top - h - 10 : y) + 'px' };
  const show = b => { clearTimeout(timer); if (cur?.b === b) return; hide(); const t = document.getElementById(b.dataset.tip); t.showPopover(); cur = { b, t }; place() };
  for (const b of $$('[data-tip]')) {
    const t = document.getElementById(b.dataset.tip), leave = e => e.pointerType == 'mouse' && !pinned && !b.matches(':focus-visible') && later(hide, 300);
    b.addEventListener('pointerenter', e => e.pointerType == 'mouse' && later(() => show(b), 100)); t.addEventListener('pointerenter', () => clearTimeout(timer)); b.addEventListener('pointerleave', leave); t.addEventListener('pointerleave', leave);
    b.addEventListener('focus', () => b.matches(':focus-visible') && show(b)); b.addEventListener('blur', hide); b.addEventListener('click', () => { if (cur?.b === b && pinned) hide(); else { show(b); pinned = true } });
  }
  addEventListener('keydown', e => e.key == 'Escape' && hide()); addEventListener('pointerdown', e => cur && !cur.b.contains(e.target) && !cur.t.contains(e.target) && hide()); addEventListener('scroll', place, { passive: true }); addEventListener('resize', place);
};
if (document.readyState == 'loading') addEventListener('DOMContentLoaded', tips); else tips();
const api = { seconds: 0, loops: false, clock: null, sounds: null, hits, foley, scene, pen, humanoid, dog, drone, robot, person, lens, aim, hull, trace, drag, tell, clamp, mix, soft, random, strokes, FRAME: LETTERS[92], still, ready: [] };
return api;
})();
