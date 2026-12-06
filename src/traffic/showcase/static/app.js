// State, controls, the two sources (live stream and recordings) and the player.
"use strict";
const DATA = JSON.parse(byId("data").textContent);
const METHODS = { baseline: ["Fixed baseline", "#3987e5"], ga: ["GA plan", "#199e70"], gp: ["GP rule", "#c98500"], actuated: ["SUMO actuated", "#9085e9"] };
const ROWS = [["mean_delay", "Mean delay (s per vehicle)", 1], ["avg_wait", "Average wait (s)", 1], ["avg_queue", "Average queue (vehicles)", 1],
              ["max_queue", "Longest queue (vehicles)", 0], ["max_wait", "Longest wait (s)", 0], ["throughput", "Vehicles through", 0], ["n_uninserted", "Vehicles that never got in", 0]];

let source = DATA.live ? "live" : "recorded";
let run = null, stream = null, t = 0, speed = 4, playing = true, previous = null, revealed = false, chartMap = null, tab = "road", ticket = 0;
const chosen = new Set(["baseline", "ga", "gp"]);

const shownMethods = () => run ? run.methods.filter(m => source === "live" || chosen.has(m.key)) : [];
const total = () => run ? run.warmup + run.duration : 1;
function available() {                                   // last second every running method has reached
  const running = shownMethods().filter(m => !m.error);
  return running.length ? Math.min(...running.map(m => m.frames.length)) - 1 : Math.max(-1, ...shownMethods().map(m => m.frames.length - 1));
}
const shownTime = () => Math.max(0, Math.min(t, available()));

function banner(message) {
  byId("banner").hidden = !message;
  byId("banner").querySelector("span").textContent = message ?? "";
  byId("fallback").hidden = !DATA.recordings.length || source === "recorded";
}

function buildRun() {
  revealed = false; byId("table").innerHTML = "";
  byId("title").textContent = run ? `${run.scenario}, seed ${run.seed}${source === "live" ? ", simulated live by SUMO" : ", recorded SUMO run"}${run.official ? "" : " (custom traffic, not part of the evaluation)"}` : "";
  byId("panels").innerHTML = "";
  for (const m of shownMethods()) {
    const panel = document.createElement("div"); panel.className = "panel";
    panel.innerHTML = `<div class="name"><span class="dot" style="background:${METHODS[m.key][1]}"></span><span></span></div><canvas class="road"></canvas>
      <div class="stats"><div><span>Queued now</span><b data-q>0</b></div><div><span title="Only vehicles that have already finished">Delay, finished</span><b data-d>–</b></div><div><span>Through</span><b data-n>0</b></div></div>
      <canvas class="strip"></canvas><div class="phase"></div>`;
    panel.querySelector(".name span:last-child").textContent = m.label;
    byId("panels").append(panel); m.panel = panel;
  }
  byId("legend").innerHTML = shownMethods().map(m => `<label><span class="dot" style="background:${METHODS[m.key][1]}"></span>${METHODS[m.key][0]}</label>`).join("");
  byId("seek").max = total() - 1;
  draw();
}

function drawQueueChart(cursor = null) {
  if (!run) return;
  const upTo = Math.floor(shownTime()) + 1;
  const lines = shownMethods().map(m => ({ color: METHODS[m.key][1], values: m.frames.slice(0, upTo).map(f => f.q) }));
  chartMap = drawLines(byId("queueChart"), lines, total(), { xLabel: i => `${i} s`, shadeUntil: run.warmup, cursor: cursor ?? upTo - 1 });
}

function drawResults() {
  const list = shownMethods(), ready = list.length && list.every(m => m.metrics || m.error);
  byId("reveal").hidden = revealed; byId("reveal").disabled = !ready;
  const open = ready && (revealed || shownTime() >= total() - 1);
  if (!open) { byId("table").innerHTML = `<p class="dim">${ready ? "Shown when playback reaches the end." : source === "live" && run && !stream ? "This run did not finish." : "Waiting for the simulation to finish."}</p>`; return; }
  const cell = (m, key, digits) => `<td>${m.metrics ? m.metrics[key].toFixed(digits) : "–"}</td>`;
  const check = m => m.error ? "failed" : m.matches === true ? "✓ same as saved" : m.matches === false ? "✗ differs" : "not in evaluation";
  byId("table").innerHTML = `<div class="scroll"><table><tr><th>Measured over ${run.duration} s after warm-up</th>${list.map(m => `<th>${METHODS[m.key][0]}</th>`).join("")}</tr>
    ${ROWS.map(([key, name, digits]) => `<tr><td>${name}</td>${list.map(m => cell(m, key, digits)).join("")}</tr>`).join("")}
    <tr><td>Check against saved evaluation</td>${list.map(m => `<td>${check(m)}</td>`).join("")}</tr></table></div>`;
}

function draw() {
  const now = shownTime(), second = Math.floor(now), have = available();
  byId("seek").value = Math.floor(t);
  byId("clock").textContent = !run ? "" : t > have && have < total() - 1 ? `simulating… ${Math.max(0, have)} of ${total()} s ready` : `${second} s of ${total()} s${second < run.warmup ? " (warm-up)" : ""}`;
  byId("play").textContent = playing ? "Pause" : "Play";
  if (tab === "road") {
    for (const m of shownMethods()) {
      const q = s => m.panel.querySelector(s), frame = m.frames[Math.min(second, m.frames.length - 1)];
      drawRoad(q("canvas.road"), m.frames, now);
      q("[data-q]").textContent = frame?.q ?? 0; q("[data-d]").textContent = frame?.d == null ? "–" : `${frame.d.toFixed(1)} s`; q("[data-n]").textContent = frame?.n ?? 0;
      drawStrip(q(".strip"), m.frames, second, total());
      q(".phase").textContent = m.error ? `Failed: ${m.error}` : frame ? phaseName(frame.s) : "Starting…";
    }
    drawQueueChart(); drawResults();
  } else if (tab === "gp") {
    const gp = run?.methods.find(m => m.key === "gp");
    drawRoad(byId("gpRoad"), gp?.frames ?? [], now);
    const frame = gp?.frames[Math.min(second, gp.frames.length - 1)];
    byId("gpSignal").textContent = frame ? `Signal now: ${phaseName(frame.s)}. Queued: ${frame.q}.` : "";
    drawScores(gp, now);
  }
}

function startPlayback() { t = run.warmup; playing = true; buildRun(); }

function stopStream() { if (stream) { stream.close(); stream = null; } }

function liveQuery() {
  const scenario = byId("scenario").value, params = new URLSearchParams({ scenario, methods: [...chosen].join(",") });
  if (scenario === "custom") { for (const id of ["volume", "n", "e", "s", "w", "left"]) params.set(id, byId(id).value); params.set("seed", byId("customSeed").value); }
  else params.set("seed", byId("seed").value);
  return "/api/stream?" + params;
}

async function explain(url) {                             // why the server refused, if it is there at all
  const abort = new AbortController();
  try {
    const response = await fetch(url, { signal: abort.signal });
    if (response.status === 400) return (await response.json()).error;
    return "the connection to the simulation was lost";
  } catch { return "the local server is not answering"; }
  finally { abort.abort(); }
}

function runLive() {
  stopStream(); banner(null); ticket++;
  if (!chosen.size) return banner("Choose at least one method.");
  const url = liveQuery(), mine = ticket; run = null; buildRun();
  byId("title").textContent = "Starting SUMO…";
  stream = new EventSource(url);
  stream.onmessage = event => {
    const message = JSON.parse(event.data), method = run?.methods.find(m => m.key === message.method);
    if (message.type === "start") { run = { ...message, methods: message.methods.map(m => ({ ...m, frames: [] })) }; startPlayback(); }
    else if (message.type === "frames") method.frames.push(...message.frames);
    else if (message.type === "done") { method.metrics = message.metrics; method.matches = message.matches; }
    else if (message.type === "error") { method.error = message.message; banner(`${METHODS[method.key][0]} failed: ${message.message}`); }
    else if (message.type === "end") stopStream();
  };
  stream.onerror = async () => {                          // closing at once stops the browser from starting a new run
    const started = run !== null; stopStream();
    const reason = started ? "the connection to the simulation was lost" : await explain(url);
    if (mine === ticket) { banner(`Live run failed: ${reason}.`); if (!started) byId("title").textContent = ""; }
  };
}

async function unpack(text) {
  const bytes = Uint8Array.from(atob(text), c => c.charCodeAt(0));
  return JSON.parse(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).text());
}

async function showRecording(index) {
  stopStream(); const mine = ++ticket;
  const recording = DATA.recordings[index]; if (!recording) { run = null; buildRun(); return; }
  byId("recording").value = index; byId("title").textContent = "Opening the recording…";
  try {
    const loaded = await unpack(recording.packed);
    if (mine !== ticket) return;
    run = loaded; startPlayback();
  } catch (error) { banner(`The recording could not be opened: ${error.message}`); }
}

function setSource(next) {
  source = next; stopStream(); banner(null); ticket++;
  document.querySelectorAll("[data-source]").forEach(b => b.classList.toggle("on", b.dataset.source === source));
  document.querySelectorAll(".live-only").forEach(e => e.hidden = source !== "live");
  document.querySelectorAll(".recorded-only").forEach(e => e.hidden = source !== "recorded");
  byId("custom").hidden = source !== "live" || byId("scenario").value !== "custom";
  if (source === "recorded") showRecording(+byId("recording").value || 0); else { run = null; buildRun(); }
}

function init() {
  byId("scenario").innerHTML = DATA.scenarios.map(s => `<option>${s.name}</option>`).join("") + '<option value="custom">Custom traffic…</option>';
  if (DATA.scenarios.some(s => s.name === "A_heavy_ew_heavy")) byId("scenario").value = "A_heavy_ew_heavy";
  byId("seed").innerHTML = DATA.seeds.map(s => `<option>${s}</option>`).join("");
  byId("recording").innerHTML = DATA.recordings.map((r, i) => `<option value="${i}">${r.scenario}, seed ${r.seed}</option>`).join("");
  byId("methods").innerHTML = Object.entries(METHODS).map(([key, [name]]) => `<label><input type="checkbox" value="${key}" ${chosen.has(key) ? "checked" : ""}>${name}</label>`).join("");
  byId("methods").onchange = e => { e.target.checked ? chosen.add(e.target.value) : chosen.delete(e.target.value); if (source === "recorded") buildRun(); };
  byId("scenario").onchange = () => byId("custom").hidden = byId("scenario").value !== "custom";
  document.querySelectorAll("#custom input[type=range]").forEach(input => { const show = () => input.nextElementSibling.textContent = input.value; input.oninput = show; show(); });
  document.querySelectorAll("[data-source]").forEach(b => b.onclick = () => setSource(b.dataset.source));
  document.querySelector('[data-source="live"]').disabled = !DATA.live;
  document.querySelector('[data-source="recorded"]').disabled = !DATA.recordings.length;
  byId("run").onclick = runLive;
  byId("recording").onchange = e => { banner(null); showRecording(+e.target.value); };
  byId("fallback").onclick = () => {
    const wanted = run?.scenario ?? byId("scenario").value;
    byId("recording").value = Math.max(0, DATA.recordings.findIndex(r => r.scenario === wanted));
    if (!chosen.size) chosen.add("baseline");
    setSource("recorded");
  };
  byId("play").onclick = () => { playing = !playing; if (playing && run && t >= total() - 1) t = run.warmup; draw(); };
  byId("speeds").onclick = e => { if (!e.target.dataset.speed) return; speed = +e.target.dataset.speed; [...byId("speeds").children].forEach(b => b.classList.toggle("on", b === e.target)); };
  byId("seek").oninput = e => { t = +e.target.value; draw(); };
  byId("skip").onclick = () => { if (run) { t = run.warmup; draw(); } };
  byId("reveal").onclick = () => { revealed = true; drawResults(); };
  const forecastChart = initForecast(DATA.forecast);
  drawTree(DATA.gp.tree); byId("rule").textContent = DATA.gp.expr;
  document.querySelectorAll(".tab").forEach(button => button.onclick = () => {
    tab = button.dataset.tab;
    document.querySelectorAll(".tab").forEach(b => b.classList.toggle("on", b === button));
    for (const name of ["road", "gp", "forecast"]) byId("tab-" + name).hidden = name !== tab;
    byId("player").hidden = byId("setup").hidden = tab === "forecast";
    tab === "forecast" ? forecastChart() : draw();
  });
  hover(byId("queueChart"), byId("queueChart").nextElementSibling, () => chartMap,
    i => i > shownTime() ? null : `<b>${i} s</b>` + shownMethods().map(m => `<br><span class="dot" style="background:${METHODS[m.key][1]}"></span> ${METHODS[m.key][0]}: ${m.frames[i]?.q ?? "–"}`).join(""),
    drawQueueChart);
  window.onresize = () => tab === "forecast" ? forecastChart() : draw();
  setSource(source);
}

function loop(now) {
  if (previous !== null && playing && run && tab !== "forecast") {
    const limit = Math.max(run.warmup, available());       // wait for the simulation rather than run ahead of it
    if (t < limit) t = Math.min(limit, t + Math.min(now - previous, 100) / 1000 * speed);
    if (t >= total() - 1) { t = total() - 1; playing = false; }
    draw();
  } else if (run && !playing && stream) draw();
  previous = now; requestAnimationFrame(loop);
}
init(); requestAnimationFrame(loop);
