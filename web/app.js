"use strict";
// All text from the server is inserted with textContent (never innerHTML): team/player names come from a scraped source.
const $ = (id) => document.getElementById(id);
let es = null, chart = null, ticks = [], meta = {}, currentKey = null;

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
                         pointRadius: 4, pointStyle: "circle" }] },
    options: {
      animation: false, maintainAspectRatio: false, responsive: true,
      scales: {
        x: { type: "linear", min: 0, max: 240, ticks: { color: "#9099ab", callback: (v) => (v % 60 === 0 ? (v < 120 ? v / 6 : (v - 120) / 6) + " ov" : ""), stepSize: 30 },
             grid: { color: (c) => (c.tick.value === 120 ? "#9099ab" : "#262b36") } },
        y: { min: 0, max: 100, ticks: { color: "#9099ab", callback: (v) => v + "%" }, grid: { color: (c) => (c.tick.value === 50 ? "#9099ab" : "#262b36") } },
      },
      plugins: { legend: { display: false },
        tooltip: { callbacks: { label: (c) => (c.datasetIndex === 1 ? "Wicket" : `${nameOf(meta.team1)}: ${c.parsed.y.toFixed(1)}%`) } } },
    },
  });
}

function redraw() {
  if (!chart) return;
  chart.data.datasets[0].data = ticks.map((t) => ({ x: t.x, y: t.p_team1 * 100 }));
  chart.data.datasets[1].data = ticks.filter((t) => t.wicket).map((t) => ({ x: t.x, y: t.p_team1 * 100 }));
  chart.update("none");
  const last = ticks[ticks.length - 1];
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
  const lb = [...ticks].reverse().find((t) => t.legal !== undefined && t.runs !== null && t.runs !== undefined);
  $("lastBall").textContent = lb ? `Last ball: ${lb.wicket ? "WICKET" : lb.runs + (lb.legal ? "" : " (extra)")}${lb.bowler && lb.batter ? " · " + lb.bowler + " to " + lb.batter : ""}` : "";
  const note = $("reliability");
  if (meta.note) { note.hidden = false; note.textContent = meta.note; }
  else if (last.reliability === "low") { note.hidden = false; note.textContent = "1st-innings estimate: this part of the model is the least reliable (capped at 10–90%). It becomes much sharper once a target is set."; }
  else { note.hidden = true; }
}

function applyMeta(m, status) {
  meta = m || {};
  $("match").hidden = false;
  $("t1").querySelector(".code").textContent = meta.team1_name || meta.team1 || "";
  $("t2").querySelector(".code").textContent = meta.team2_name || meta.team2 || "";
  $("status").textContent = status || "";
  const bits = [meta.venue, meta.date, meta.toss, meta.day_night === true ? "day-night" : null].filter(Boolean);
  $("meta").textContent = bits.join(" · ") + (meta.source === "replay" ? " · REPLAY of a finished match" : "");
}

function open(key) {
  if (es) es.close();
  currentKey = key; ticks = [];
  buildChart();
  es = new EventSource("/api/stream/" + encodeURIComponent(key));
  es.addEventListener("history", (e) => { const d = JSON.parse(e.data); applyMeta(d.meta, d.status); ticks = d.ticks; redraw(); });
  es.addEventListener("tick", (e) => { ticks.push(JSON.parse(e.data).tick); redraw(); });
  es.addEventListener("status", (e) => { const d = JSON.parse(e.data); $("status").textContent = d.status; });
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
  $("replayBtn").onclick = async () => {
    const id = $("replaySelect").value; if (!id) return;
    const resp = await fetch("/api/replay/" + id + "?rate=8", { method: "POST" });
    const r = await resp.json();
    if (!resp.ok) { $("match").hidden = false; $("status").textContent = r.detail || "replay failed"; return; }
    open(r.key);
  };
  await loadReplays();
  await loadLive();
  setInterval(loadLive, 20000);
}
init();
