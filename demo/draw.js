// Drawing the pages share, on top of the style kit in kit/kit.js. Solid is what is there. Hollow is what the robot expects.
const { Kit } = window;
export const BIGGER = 1.5; // the robot is drawn this much larger than life, so that it can be recognised

/** A pen for one canvas, looking down at the floor. fit: points to keep in view, box(p): where on the canvas they may go. */
export function stage(canvas, { cam, fit, box, changed }) {
  const p = Kit.pen(canvas), home = canvas.closest('section');
  const place = () => {
    const b = canvas.getBoundingClientRect(); p.w = b.width; p.h = b.height; p.d = 0; if (!p.w) return;
    const words = [...home.querySelectorAll('.head > *, .panel > *, .act, .also')].filter(e => e.offsetParent && !e.matches('.note')).map(e => e.getBoundingClientRect());
    p.keep = words.map(r => [r.left - b.left - 20, r.top - b.top - 10, r.right - b.left + 20, r.bottom - b.top + 10]); // no floor under the words
    p.look(cam(), typeof fit === 'function' ? fit() : fit, box(p), false); p.weight = Kit.clamp(p.see.F / p.see.dist / 70, .62, 1.1); changed?.();
  };
  const watch = new ResizeObserver(place); for (const e of [canvas, home.querySelector('.panel')]) if (e) watch.observe(e); place(); return p;
}
/** Where on the floor a point of the canvas is, in metres. */
export function floorAt({ see: { p, f, r, u, F, cx, cy } }, a, b) {
  const way = f.map((v, i) => v + r[i] * (a - cx) / F - u[i] * (b - cy) / F), far = -p[2] / way[2]; return [p[0] + way[0] * far, p[1] + way[1] * far];
}
/** A person from above, with a point at the front. */
export function person(p, x, y, head, { hollow = false, size = 1 } = {}) {
  if (size < .05) return; const r = .24 * size, path = new Path2D, at = (a, k) => p.see(x + r * k * Math.cos(head + a), y + r * k * Math.sin(head + a));
  path.moveTo(...at(0, 1.75).slice(0, 2)); for (let i = 0; i <= 14; i++) path.lineTo(...at(.72 + (2 * Math.PI - 1.44) * i / 14, 1).slice(0, 2)); path.closePath();
  const { g } = p; g.lineJoin = 'round'; g.strokeStyle = p.paper; g.lineWidth = hollow ? 6 : 3; g.stroke(path);
  if (hollow) { g.strokeStyle = p.ink; g.lineWidth = 3.6 * p.weight; g.stroke(path) } g.fillStyle = hollow ? p.paper : p.ink; g.fill(path);
}
/** The robot dog. walked: metres so far, speed: metres a second. */
export function robot(p, dog, { x, y, yaw, walked = 0, speed = 0 }) {
  const { g } = p, [a, b] = p.see(x, y), go = Math.min(1, Math.max(0, speed) / 1.2); dog.trot(x, y, yaw, walked / BIGGER / (dog.CYCLE * Math.max(.35, go)), { go });
  g.save(); g.translate(a, b); g.scale(BIGGER, BIGGER); g.translate(-a, -b); dog.draw(g, p.see, p.ink, p.paper, false, .42); g.restore();
}
/** The square it is heading for. */
export const goal = (p, x, y, s = .42) => p.line([[x - s, y - s], [x + s, y - s], [x + s, y + s], [x - s, y + s]], { width: 4, close: true, halo: 3 });
/** A cross where it bumped into someone. */
export function bump(p, x, y, s = .32) { for (const width of [14, 6]) { const ink = p.ink; if (width === 14) p.ink = p.paper; p.line([[x - s, y - s], [x + s, y + s]], { width }); p.line([[x - s, y + s], [x + s, y - s]], { width }); p.ink = ink } }
/** Square points along a route that was already driven. */
export const dots = (p, path, every = 4) => path.forEach((q, i) => i % every || p.mark(q, 6));
/** Buttons of which one is chosen. */
export function choices(box, value, changed) {
  const show = v => box.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b.dataset.n === String(v))); show(value);
  box.addEventListener('click', e => { const b = e.target.closest('button'); if (b && b.getAttribute('aria-pressed') !== 'true') { show(b.dataset.n); changed(b.dataset.n) } }); return show;
}
