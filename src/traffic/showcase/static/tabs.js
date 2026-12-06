// The GP rule tab and the forecast tab.
"use strict";
const byId = id => document.getElementById(id);
const NODE_NAMES = { if_gt: "if a > b", mul: "×", pdiv: "÷", add: "+", sub: "−", max: "max", min: "min" };

function drawTree(tree) {
  let leaves = 0, depth = 0;
  const place = (node, level) => {
    depth = Math.max(depth, level);
    const kids = node.children.map(c => place(c, level + 1));
    const x = kids.length ? (kids[0].x + kids.at(-1).x) / 2 : leaves++;
    return { x, level, label: NODE_NAMES[node.label] ?? node.label, kids };
  };
  const root = place(tree, 0), dx = 118, dy = 66, px = n => n.x * dx + dx / 2, py = n => n.level * dy + 22;
  const parts = [];
  (function walk(n) {
    for (const c of n.kids) { parts.push(`<line x1="${px(n)}" y1="${py(n)}" x2="${px(c)}" y2="${py(c)}" stroke="#4a5870" stroke-width="1.5"/>`); walk(c); }
    const width = Math.min(dx - 8, n.label.length * 8 + 22), fill = n.kids.length ? "#25324a" : "#14382a";
    parts.push(`<rect x="${px(n) - width / 2}" y="${py(n) - 15}" width="${width}" height="30" rx="8" fill="${fill}" stroke="#4a5870"/>` +
               `<text x="${px(n)}" y="${py(n) + 5}" text-anchor="middle" fill="#e8edf4" font-size="13">${n.label.replace(">", "&gt;")}</text>`);
  })(root);
  byId("tree").innerHTML = `<svg viewBox="0 0 ${leaves * dx} ${depth * dy + 46}" role="img" aria-label="rule tree">${parts.join("")}</svg>`;
}

function drawScores(method, shown) {
  let entry = null, at = 0;
  for (let i = Math.min(Math.floor(shown), (method?.frames.length ?? 0) - 1); i >= 0; i--) if (method.frames[i].gp) { entry = method.frames[i].gp; at = i; break; }
  if (!entry) { byId("scores").innerHTML = `<p class="dim">${method ? "No decision yet." : "This run has no GP rule. Include it to see its scores."}</p>`; return; }
  const top = Math.max(1e-9, ...entry.s.map(v => Math.abs(v ?? 0)));
  byId("scores").innerHTML = PHASES.map((p, i) => {
    const v = entry.s[i];
    return `<div class="score${entry.c === i ? " chosen" : ""}"><span>${p.name}${entry.c === i ? " ✓" : ""}</span>` +
           `<div class="bar"><i style="width:${v === null ? 0 : Math.max(0, v) / top * 100}%"></i></div><b>${v === null ? "–" : v.toFixed(2)}</b></div>`;
  }).join("") + `<p class="dim">Decision at ${at} s.${entry.c === null ? " No phase could be chosen." : ""}</p>`;
}

// fixed colour per forecaster, whichever ones are switched on
const MODELS = { stacking: ["Stacking", "#3987e5"], lgbm: ["LightGBM", "#199e70"], rf: ["Random forest", "#c98500"], mlp: ["Neural network", "#008300"],
                 ridge: ["Ridge", "#9085e9"], same_hour_last_week: ["Same hour last week", "#e66767"], average: ["Simple average", "#8c9bb0"] };
const shownModels = new Set(["stacking", "same_hour_last_week"]);

function initForecast(forecast) {
  const days = forecast.days;
  if (!days.length) { byId("tab-forecast").innerHTML = '<div class="card">No forecast results found.</div>'; return () => {}; }
  byId("day").innerHTML = days.map((d, i) => `<option value="${i}">${d.name.replace(/^C_/, "").replace("_", " ")}</option>`).join("");
  byId("series").innerHTML = `<label><span class="dot" style="background:#e8edf4"></span>Actual</label>` + Object.entries(MODELS)
    .filter(([key]) => key in days[0].series)
    .map(([key, [name, color]]) => `<label><input type="checkbox" value="${key}" ${shownModels.has(key) ? "checked" : ""}><span class="dot" style="background:${color}"></span>${name}</label>`).join("");
  const canvas = byId("forecastChart"); let map = null;
  const day = () => days[+byId("day").value];
  const hour = i => `${String(i).padStart(2, "0")}:00`;
  function chart(cursor = null) {
    const lines = [...shownModels].filter(k => k in day().series).map(k => ({ values: day().series[k], color: MODELS[k][1], dash: k === "average" ? [5, 4] : [] }));
    lines.push({ values: day().series.actual, color: "#e8edf4", width: 2.8 });
    map = drawLines(canvas, lines, 24, { xLabel: hour, cursor });
  }
  function levels() {
    const d = day(), row = (name, list) => `<div class="levels"><div>${name}</div>${list.map((l, i) => `<div class="l-${l}${d.picked[i] !== d.true[i] && name === "Picked" ? " wrong" : ""}" title="${hour(i)} ${l}">${l[0].toUpperCase()}</div>`).join("")}</div>`;
    const right = d.picked.filter((l, i) => l === d.true[i]).length;
    byId("levels").innerHTML = row("Picked", d.picked) + row("True", d.true) + `<p class="dim">The selector (stacking forecast) picked the right level in ${right} of 24 hours. Outlined hours are wrong.</p>`;
  }
  function errors() {
    if (!forecast.metrics.length) { byId("errors").innerHTML = '<p class="dim">No metrics file found.</p>'; return; }
    byId("errors").innerHTML = `<div class="scroll"><table><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>R²</th></tr>${forecast.metrics.map(m => `<tr><td>${MODELS[m.model]?.[0] ?? m.model}</td><td>${m.mae.toFixed(1)}</td><td>${m.rmse.toFixed(1)}</td><td>${m.r2.toFixed(3)}</td></tr>`).join("")}</table></div>`;
  }
  byId("day").onchange = () => { chart(); levels(); };
  byId("series").onchange = e => { e.target.checked ? shownModels.add(e.target.value) : shownModels.delete(e.target.value); chart(); };
  hover(canvas, canvas.nextElementSibling, () => map,
    i => `<b>${hour(i)}</b><br>Actual ${Math.round(day().series.actual[i])}` + [...shownModels].filter(k => k in day().series).map(k => `<br><span class="dot" style="background:${MODELS[k][1]}"></span> ${MODELS[k][0]} ${Math.round(day().series[k][i])}`).join(""),
    chart);
  levels(); errors();
  return chart;
}
