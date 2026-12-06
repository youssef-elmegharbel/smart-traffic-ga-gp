// Drawing: the intersection, the signal strip and the line charts.
"use strict";
const SPAN = 104, SIZE = 900, K = SIZE / SPAN;        // metres shown, canvas pixels, pixels per metre
const X = x => SIZE / 2 + x * K, Y = y => SIZE / 2 - y * K;
const LIGHT = { G: "#3dff8f", g: "#3dff8f", y: "#ffd43b", r: "#ff4d4d" };
// one stop bar per incoming lane: [signal link index, x0, y0, x1, y1]
const BARS = [[0, -6.4, 10.4, -3.2, 10.4], [2, -3.2, 10.4, 0, 10.4], [3, 10.4, 6.4, 10.4, 3.2], [5, 10.4, 3.2, 10.4, 0],
              [6, 6.4, -10.4, 3.2, -10.4], [8, 3.2, -10.4, 0, -10.4], [9, -10.4, -6.4, -10.4, -3.2], [11, -10.4, -3.2, -10.4, 0]];
// phases in signal order, with the link that tells whether each one is green
const PHASES = [{ name: "North–south through + right", link: 0, color: "#3dff8f" }, { name: "North–south left", link: 2, color: "#33c7b0" },
                { name: "East–west through + right", link: 3, color: "#6cb6ff" }, { name: "East–west left", link: 5, color: "#b794f6" }];
const phaseOf = state => PHASES.find(p => /g/i.test(state[p.link]));
const phaseName = state => phaseOf(state)?.name ?? (state.includes("y") ? "Yellow" : "All red");
const phaseColor = state => phaseOf(state)?.color ?? (state.includes("y") ? "#ffd43b" : "#ff4d4d");

function rect(g, x0, y0, x1, y1, color) { g.fillStyle = color; g.fillRect(X(x0), Y(y1), (x1 - x0) * K, (y1 - y0) * K); }
function seg(g, x0, y0, x1, y1, color, width, dash = []) {
  g.strokeStyle = color; g.lineWidth = width * K; g.setLineDash(dash.map(d => d * K));
  g.beginPath(); g.moveTo(X(x0), Y(y0)); g.lineTo(X(x1), Y(y1)); g.stroke(); g.setLineDash([]);
}

const scenery = (() => {
  const canvas = document.createElement("canvas"); canvas.width = canvas.height = SIZE;
  const g = canvas.getContext("2d"), H = SPAN / 2, R = 6.4;
  let state = 7; const rnd = () => (state = (state * 16807) % 2147483647) / 2147483647;
  const grass = g.createRadialGradient(SIZE / 2, SIZE / 2, 60, SIZE / 2, SIZE / 2, SIZE * .75);
  grass.addColorStop(0, "#24402f"); grass.addColorStop(1, "#16281f");
  g.fillStyle = grass; g.fillRect(0, 0, SIZE, SIZE);
  for (const [sx, sy] of [[-1, 1], [1, 1], [-1, -1], [1, -1]]) {
    for (let i = 0; i < 4; i++) {                       // blocks with a soft shadow
      const w = 12 + rnd() * 11, h = 10 + rnd() * 11;
      const x = sx * (18 + (i % 2) * 24 + rnd() * 4), y = sy * (18 + Math.floor(i / 2) * 24 + rnd() * 4);
      const x0 = Math.min(x, x + sx * w), y0 = Math.min(y, y + sy * h);
      g.save(); g.shadowColor = "#0008"; g.shadowBlur = 14; g.shadowOffsetX = 7; g.shadowOffsetY = 8;
      rect(g, x0, y0, x0 + w, y0 + h, ["#39465a", "#44506a", "#4b4458", "#3d5560"][Math.floor(rnd() * 4)]); g.restore();
      rect(g, x0 + 1.2, y0 + 1.2, x0 + w - 1.2, y0 + h - 1.2, "#ffffff0d");
    }
    for (let i = 0; i < 14; i++) {                      // trees along the streets
      const along = 17 + rnd() * 46, off = 11.8 + rnd() * 2.4;
      const x = sx * (i % 2 ? along : off), y = sy * (i % 2 ? off : along);
      g.fillStyle = "#0005"; g.beginPath(); g.arc(X(x + .6), Y(y - .6), 1.7 * K, 0, 7); g.fill();
      g.fillStyle = rnd() > .5 ? "#3f7a4c" : "#4f8f58"; g.beginPath(); g.arc(X(x), Y(y), 1.6 * K, 0, 7); g.fill();
    }
  }
  rect(g, -R - 3, -H, R + 3, H, "#6b7280"); rect(g, -H, -R - 3, H, R + 3, "#6b7280");          // pavements
  rect(g, -R, -H, R, H, "#2b2f38"); rect(g, -H, -R, H, R, "#2b2f38"); rect(g, -10.4, -10.4, 10.4, 10.4, "#2b2f38");
  for (const d of [1, -1]) {
    seg(g, 0, d * 10.4, 0, d * H, "#f2c94c", .3); seg(g, d * 10.4, 0, d * H, 0, "#f2c94c", .3);
    for (const o of [-3.2, 3.2]) { seg(g, o, d * 10.4, o, d * H, "#cfd6e0aa", .2, [3, 4]); seg(g, d * 10.4, o, d * H, o, "#cfd6e0aa", .2, [3, 4]); }
    for (let o = -5.6; o <= 5.7; o += 1.6) {             // crosswalks
      rect(g, o - .4, d > 0 ? 11 : -14, o + .4, d > 0 ? 14 : -11, "#e5e9f0b0");
      rect(g, d > 0 ? 11 : -14, o - .4, d > 0 ? 14 : -11, o + .4, "#e5e9f0b0");
    }
  }
  g.font = "600 22px Segoe UI, sans-serif"; g.fillStyle = "#cfd6e0"; g.textAlign = "center"; g.textBaseline = "middle";
  const edge = H - 4;
  for (const [t, x, y] of [["N", -9.5, edge], ["S", 9.5, -edge], ["E", edge, 9.5], ["W", -edge, -9.5]]) g.fillText(t, X(x), Y(y));
  return canvas;
})();

// A frame's vehicles as id -> [x, y, angle, waited]
function cars(frame) {
  const out = new Map(), c = frame.c;
  for (let i = 0; i < c.length; i += 5) out.set(c[i], [c[i + 1] / 10, c[i + 2] / 10, c[i + 3], c[i + 4]]);
  return out;
}

function pose(a, b, u) {                                 // smooth curve between two recorded positions
  const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
  const heading = deg => [Math.sin(deg * Math.PI / 180), Math.cos(deg * Math.PI / 180)];
  const ha = heading(a[2]), hb = heading(b[2]), u2 = u * u, u3 = u2 * u;
  const w = [2 * u3 - 3 * u2 + 1, u3 - 2 * u2 + u, -2 * u3 + 3 * u2, u3 - u2];
  const at = i => w[0] * a[i] + w[1] * ha[i] * len + w[2] * b[i] + w[3] * hb[i] * len;
  const turn = ((b[2] - a[2] + 540) % 360) - 180;
  return [at(0), at(1), a[2] + turn * u];
}

function drawCar(g, x, y, angle, waited) {
  g.save(); g.translate(X(x), Y(y)); g.rotate(angle * Math.PI / 180); g.scale(K, K);
  g.fillStyle = "#0007"; g.beginPath(); g.roundRect(-.7, .5, 2.1, 5, .6); g.fill();
  g.fillStyle = waited >= 30 ? "#ff5d5d" : waited > 0 ? "#ffc14d" : "#6cb6ff";
  g.beginPath(); g.roundRect(-1.05, 0, 2.1, 5, .65); g.fill();          // the origin is the front bumper
  g.fillStyle = "#10151e"; g.beginPath(); g.roundRect(-.85, 1.2, 1.7, 1.15, .3); g.fill(); g.fillRect(-.8, 3.7, 1.6, .55);
  g.fillStyle = "#fff6c8"; g.fillRect(-.88, .08, .5, .35); g.fillRect(.38, .08, .5, .35);
  g.fillStyle = waited > 0 ? "#ff2a2a" : "#7a2020"; g.fillRect(-.88, 4.62, .5, .32); g.fillRect(.38, 4.62, .5, .32);
  g.restore();
}

function drawRoad(canvas, frames, t) {
  if (canvas.width !== SIZE) canvas.width = canvas.height = SIZE;
  const g = canvas.getContext("2d");
  g.drawImage(scenery, 0, 0);
  if (!frames.length) return;
  const i = Math.max(0, Math.min(Math.floor(t), frames.length - 1)), j = Math.min(i + 1, frames.length - 1);
  const u = Math.max(0, Math.min(t - i, 1)), state = frames[i].s;
  for (const [link, x0, y0, x1, y1] of BARS) {
    const color = LIGHT[state[link]], flat = y0 === y1, pad = .25;
    g.save(); g.shadowColor = color; g.shadowBlur = state[link] === "r" ? 5 : 22;
    seg(g, x0 + (flat ? pad : 0), y0 + (flat ? 0 : Math.sign(y1 - y0) * pad), x1 - (flat ? pad : 0), y1 - (flat ? 0 : Math.sign(y1 - y0) * pad), color, .8);
    g.restore();
    if (state[link] !== "r") {                            // faint wash back along a lane that may go
      const mx = (x0 + x1) / 2, my = (y0 + y1) / 2, ox = flat ? 0 : Math.sign(mx), oy = flat ? Math.sign(my) : 0;
      const wash = g.createLinearGradient(X(mx), Y(my), X(mx + ox * 20), Y(my + oy * 20));
      wash.addColorStop(0, color + "55"); wash.addColorStop(1, color + "00");
      seg(g, mx, my, mx + ox * 20, my + oy * 20, wash, 3);
    }
  }
  const next = cars(frames[j]);
  for (const [id, a] of cars(frames[i])) {
    const b = next.get(id);
    if (!b) { if (u < .5) drawCar(g, a[0], a[1], a[2], a[3]); continue; }
    const [x, y, angle] = pose(a, b, u);
    drawCar(g, x, y, angle, b[3]);
  }
}

function sized(canvas) {
  const box = canvas.getBoundingClientRect(), d = window.devicePixelRatio || 1;
  canvas.width = Math.round(box.width * d); canvas.height = Math.round(box.height * d);
  const g = canvas.getContext("2d"); g.scale(d, d);
  return [g, box.width, box.height];
}

function drawStrip(canvas, frames, upTo, total) {
  const [g, w, h] = sized(canvas);
  g.fillStyle = "#0d1117"; g.fillRect(0, 0, w, h);
  for (let i = 0; i <= Math.min(upTo, frames.length - 1); i++) { g.fillStyle = phaseColor(frames[i].s); g.fillRect(i / total * w, 0, w / total + .6, h); }
}

const PAD = { l: 44, r: 10, t: 8, b: 22 };
// Line chart with one y axis. lines: [{values, color, width, dash}]; returns the x pixel -> index mapping.
function drawLines(canvas, lines, count, { xLabel, shadeUntil = 0, cursor = null } = {}) {
  const [g, w, h] = sized(canvas);
  const pw = w - PAD.l - PAD.r, ph = h - PAD.t - PAD.b;
  const peak = Math.max(1, ...lines.flatMap(l => l.values));
  const step = [1, 2, 5, 10, 20, 25, 50, 100, 200, 500, 1000, 2000, 5000].find(s => peak / s <= 4) ?? 10000;
  const top = Math.ceil(peak / step) * step;
  const px = i => PAD.l + (count > 1 ? i / (count - 1) : 0) * pw, py = v => PAD.t + ph - v / top * ph;
  if (shadeUntil) { g.fillStyle = "#ffffff0a"; g.fillRect(PAD.l, PAD.t, px(shadeUntil) - PAD.l, ph); g.fillStyle = "#8c9bb0"; g.font = "11px Segoe UI"; g.fillText("warm-up", PAD.l + 6, PAD.t + 11); }
  g.font = "11px Segoe UI"; g.textBaseline = "middle"; g.textAlign = "right";
  for (let v = 0; v <= top; v += step) { g.strokeStyle = "#273142"; g.lineWidth = 1; g.beginPath(); g.moveTo(PAD.l, py(v)); g.lineTo(w - PAD.r, py(v)); g.stroke(); g.fillStyle = "#8c9bb0"; g.fillText(v, PAD.l - 6, py(v)); }
  g.textAlign = "center"; g.textBaseline = "alphabetic";
  for (let n = 0; n <= 6; n++) { const i = Math.round(n / 6 * (count - 1)); g.fillStyle = "#8c9bb0"; g.fillText(xLabel(i), Math.min(px(i), w - 22), h - 6); }
  for (const line of lines) {
    g.strokeStyle = line.color; g.lineWidth = line.width ?? 2; g.setLineDash(line.dash ?? []); g.lineJoin = "round";
    g.beginPath(); line.values.forEach((v, i) => g[i ? "lineTo" : "moveTo"](px(i), py(v))); g.stroke(); g.setLineDash([]);
  }
  if (cursor !== null) { g.strokeStyle = "#e8edf488"; g.lineWidth = 1; g.beginPath(); g.moveTo(px(cursor), PAD.t); g.lineTo(px(cursor), PAD.t + ph); g.stroke(); }
  return x => Math.max(0, Math.min(count - 1, Math.round((x - PAD.l) / pw * (count - 1))));
}

// Crosshair tooltip: describe(index) returns the HTML, or null to hide.
function hover(canvas, tip, indexAt, describe, redraw) {
  canvas.onpointermove = event => {
    const map = indexAt(); if (!map) return;
    const index = map(event.offsetX), html = describe(index);
    tip.hidden = html === null; if (html === null) return;
    tip.innerHTML = html; tip.style.top = "6px";
    tip.style.left = (event.offsetX > canvas.clientWidth / 2 ? event.offsetX - tip.offsetWidth - 12 : event.offsetX + 12) + "px";
    redraw(index);
  };
  canvas.onpointerleave = () => { tip.hidden = true; redraw(null); };
}
