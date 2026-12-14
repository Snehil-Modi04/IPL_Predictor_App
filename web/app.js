"use strict";
// All text from the server is inserted with textContent (never innerHTML): team/player names come from a scraped source.
const $ = (id) => document.getElementById(id);
let es = null, chart = null, ticks = [], meta = {}, currentKey = null;
// Playback: `cur` is the tick being shown. Replays are played by the page itself (the server sends the whole match at once),
// so pause / step / scrub never spoil the result. For a live match, `playing` means "follow the latest ball".
let cur = 0, playing = true, timer = null, firstHistory = true, serverStatus = "";
const PLAY_MS = 125;                       // replay speed: 8 balls per second
const isLive = () => meta.source === "live";

// Codes (MI, IND ...) are used internally; people see full names where the server sent them.
function nameOf(code, m = meta) {
  if (!m) return code;
  if (code === m.team1) return m.team1_name || code;
  if (code === m.team2) return m.team2_name || code;
  return code;
}

function fmtOvers(balls) { return `${Math.floor(balls / 6)}.${balls % 6}`; }

function buildChart() {
  if (chart) chart.destroy();
  chart = new Chart($("chart"), {
    type: "line",
    data: { datasets: [{ data: [], parsing: false, borderColor: "#4cc2ff", backgroundColor: "rgba(76,194,255,.15)",
                         fill: { target: { value: 50 } }, pointRadius: 0, borderWidth: 2, tension: 0.15 },
                       { data: [], parsing: false, showLine: false, borderColor: "#ff5d5d", backgroundColor: "#ff5d5d",
                         pointRadius: 4, pointStyle: "circle" },
                       { data: [], parsing: false, borderColor: "#ff9f43", backgroundColor: "#ff9f43", borderDash: [5, 4],
                         borderWidth: 1.5, pointRadius: 2, tension: 0, fill: false }] },   // Cricbuzz's own number (live matches)
    options: {
      animation: false, maintainAspectRatio: false, responsive: true,
      scales: {
        x: { type: "linear", min: 0, max: 240, ticks: { color: "#9099ab", callback: (v) => (v % 60 === 0 ? (v < 120 ? v / 6 : (v - 120) / 6) + " ov" : ""), stepSize: 30 },
             grid: { color: (c) => (c.tick.value === 120 ? "#9099ab" : "#262b36") } },
        y: { min: 0, max: 100, ticks: { color: "#9099ab", callback: (v) => v + "%" }, grid: { color: (c) => (c.tick.value === 50 ? "#9099ab" : "#262b36") } },
      },
      plugins: { legend: { display: false },
        tooltip: { callbacks: { label: (c) => (c.datasetIndex === 1 ? "Wicket" : c.datasetIndex === 2 ? `Cricbuzz: ${c.parsed.y.toFixed(0)}%` : `${nameOf(meta.team1)}: ${c.parsed.y.toFixed(1)}%`) } } },
    },
  });
}

function syncControls() {
  const n = ticks.length, scrub = $("scrub");
  scrub.max = Math.max(n - 1, 0); scrub.value = cur; scrub.disabled = n < 2;
  $("prevBtn").disabled = cur <= 0; $("nextBtn").disabled = cur >= n - 1;
  const atEnd = n > 0 && cur >= n - 1;
  $("playBtn").textContent = playing ? "⏸ Pause" : isLive() ? "● Back to live" : atEnd ? "↻ Play again" : "▶ Play";
  const behind = n - 1 - cur;
  $("pos").textContent = !n ? "" : isLive() ? (playing ? "LIVE" : `${behind} ball${behind === 1 ? "" : "s"} behind live`) : `ball ${cur + 1} of ${n}`;
  // a replay is played by this page, so the server's "finished — X won" must wait until the last ball is on screen
  $("status").textContent = (meta.source === "replay" && n > 0 && !atEnd) ? "replaying" : serverStatus;
}

function redraw() {
  syncControls();
  if (!chart) return;
  const vis = ticks.slice(0, cur + 1);
  chart.data.datasets[0].data = vis.map((t) => ({ x: t.x, y: t.p_team1 * 100 }));
  chart.data.datasets[1].data = vis.filter((t) => t.wicket).map((t) => ({ x: t.x, y: t.p_team1 * 100 }));
  const cbv = vis.filter((t) => t.cb !== null && t.cb !== undefined);
  chart.data.datasets[2].data = cbv.map((t) => ({ x: t.x, y: t.cb * 100 }));
  chart.update("none");
  const cbLine = $("cbLine"), csv = $("cbCsv");
  if (cbv.length) {
    const c = cbv[cbv.length - 1], gap = (c.p_team1 - c.cb) * 100;
    const avg = cbv.reduce((a, t) => a + Math.abs(t.p_team1 - t.cb) * 100, 0) / cbv.length;
    cbLine.hidden = csv.hidden = false;
    cbLine.textContent = `${nameOf(meta.team1)} win chance — this model ${(c.p_team1 * 100).toFixed(0)}% · Cricbuzz ${(c.cb * 100).toFixed(0)}% (gap ${gap >= 0 ? "+" : ""}${gap.toFixed(1)}) · average gap over ${cbv.length} captured ball${cbv.length === 1 ? "" : "s"}: ${avg.toFixed(1)} points`;
    csv.href = "/api/compare/" + encodeURIComponent(currentKey);
  } else { cbLine.hidden = csv.hidden = true; }
  const last = vis[vis.length - 1];
  if (!last) return;
  const p1 = last.p_team1 * 100;
  $("t1").querySelector(".pct").textContent = p1.toFixed(0) + "%";
  $("t2").querySelector(".pct").textContent = (100 - p1).toFixed(0) + "%";
  $("barFill").style.width = p1 + "%";
  $("scoreLine").textContent = `${nameOf(last.bat_team)} ${last.score}/${last.wickets}`;
  $("oversLine").textContent = `(${fmtOvers(last.balls)} ov)`;
  if (last.innings === 2 && last.target) {
    const need = Math.max(last.target - last.score, 0), left = Math.max(120 - last.balls, 0);
    $("chaseLine").textContent = need > 0 ? `Target ${last.target} · need ${need} from ${left} balls` : `Target ${last.target} reached`;
  } else { $("chaseLine").textContent = last.innings === 1 ? "1st innings" : ""; }
  const lb = [...vis].reverse().find((t) => t.legal !== undefined && t.runs !== null && t.runs !== undefined);
  $("lastBall").textContent = lb ? `Last ball: ${lb.wicket ? "WICKET" : lb.runs + (lb.legal ? "" : " (extra)")}${lb.bowler && lb.batter ? " · " + lb.bowler + " to " + lb.batter : ""}` : "";
  const note = $("reliability");
  if (meta.note) { note.hidden = false; note.textContent = meta.note; }
  else if (last.reliability === "low") { note.hidden = false; note.textContent = "1st-innings estimate: this part of the model is the least reliable (capped at 10–90%). It becomes much sharper once a target is set."; }
  else { note.hidden = true; }
}

function step(d) {
  if (!ticks.length) return;
  cur = Math.min(Math.max(cur + d, 0), ticks.length - 1);
  playing = isLive() && cur >= ticks.length - 1;       // stepping pauses a replay; reaching the newest ball rejoins live
  redraw();
}

function togglePlay() {
  if (!ticks.length) return;
  if (isLive()) { playing = !playing; if (playing) cur = ticks.length - 1; }
  else if (playing) { playing = false; }
  else { if (cur >= ticks.length - 1) cur = 0; playing = true; }
  redraw();
}

function startTimer() {
  clearInterval(timer);
  timer = setInterval(() => {
    if (!playing || isLive() || !ticks.length) return;
    if (cur < ticks.length - 1) { cur++; redraw(); }
    else if (serverStatus.startsWith("finished")) { playing = false; redraw(); }   // reached the end of the match
  }, PLAY_MS);
}

function applyMeta(m, status) {
  meta = m || {};
  $("match").hidden = false;
  $("t1").querySelector(".code").textContent = meta.team1_name || meta.team1 || "";
  $("t2").querySelector(".code").textContent = meta.team2_name || meta.team2 || "";
  serverStatus = status || "";
  const bits = [meta.venue, meta.date, meta.toss, meta.day_night === true ? "day-night" : null].filter(Boolean);
  $("meta").textContent = bits.join(" · ") + (meta.source === "replay" ? " · REPLAY of a finished match" : "");
}

function open(key) {
  if (es) es.close();
  currentKey = key; ticks = []; cur = 0; playing = true; firstHistory = true; serverStatus = "";
  startTimer();
  buildChart();
  es = new EventSource("/api/stream/" + encodeURIComponent(key));
  es.addEventListener("history", (e) => {
    const d = JSON.parse(e.data); applyMeta(d.meta, d.status); ticks = d.ticks;
    if (firstHistory) { cur = isLive() ? Math.max(ticks.length - 1, 0) : 0; playing = true; firstHistory = false; }
    else cur = Math.min(cur, Math.max(ticks.length - 1, 0));            // reconnect: keep the viewer where they were
    redraw();
  });
  es.addEventListener("tick", (e) => { ticks.push(JSON.parse(e.data).tick); if (isLive() && playing) cur = ticks.length - 1; redraw(); });
  es.addEventListener("status", (e) => { serverStatus = JSON.parse(e.data).status; syncControls(); });
  es.onerror = () => { $("status").textContent = "reconnecting…"; };
}

async function loadLive() {
  try {
    const list = (await (await fetch("/api/matches")).json()).filter((m) => m.meta.source === "live");
    const sel = $("liveSelect");
    sel.replaceChildren(new Option(list.length ? "— choose —" : "— none right now —", ""));
    list.forEach((m) => sel.add(new Option(`${m.meta.team1_name || m.meta.team1} v ${m.meta.team2_name || m.meta.team2} · ${m.status}`, m.key)));
  } catch (_) { /* server restarting; try again on next tick */ }
}

async function loadReplays() {
  const season = $("replaySeason").value, comp = $("replayComp").value;
  const url = "/api/replays?limit=80" + (season ? "&season=" + season : "") + (comp ? "&comp=" + encodeURIComponent(comp) : "");
  const list = await (await fetch(url)).json();
  const sel = $("replaySelect");
  sel.replaceChildren();
  list.forEach((m) => sel.add(new Option(`${m.date} · ${m.comp.toUpperCase()} · ${m.team1_name} v ${m.team2_name} (${m.winner_name} won)`, m.match_id)));
}

async function init() {
  const ss = $("replaySeason"), cs = $("replayComp");
  cs.add(new Option("all competitions", ""));
  try {
    (await (await fetch("/api/competitions")).json()).forEach((c) => cs.add(new Option(`${c.name} (${c.matches})`, c.code)));
  } catch (_) { /* competitions list is optional */ }
  ss.add(new Option("latest", ""));
  for (let y = new Date().getFullYear(); y >= 2008; y--) ss.add(new Option(String(y), y));
  ss.onchange = loadReplays; cs.onchange = loadReplays;
  $("liveSelect").onchange = (e) => e.target.value && open(e.target.value);
  $("playBtn").onclick = togglePlay;
  $("prevBtn").onclick = () => step(-1);
  $("nextBtn").onclick = () => step(1);
  $("scrub").oninput = (e) => { cur = +e.target.value; playing = isLive() && cur >= ticks.length - 1; redraw(); };
  $("replayBtn").onclick = async () => {
    const id = $("replaySelect").value; if (!id) return;
    const resp = await fetch("/api/replay/" + id + "?rate=0", { method: "POST" });
    const r = await resp.json();
    if (!resp.ok) { $("match").hidden = false; $("status").textContent = r.detail || "replay failed"; return; }
    open(r.key);
  };
  await loadReplays();
  await loadLive();
  setInterval(loadLive, 20000);
}
init();
