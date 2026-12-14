"""FastAPI app: live poller + replays + SSE stream + static frontend (one deployable)."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi import Path as Path_
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app import replay as rp
from app.board import MatchBoard, make_tick
from app.cricsheet import find_sources
from app.model import Predictor
from app.poller import LivePoller

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = os.getenv("DATA_DIR", str(ROOT / "data"))
MODELS_DIR = os.getenv("MODELS_DIR", str(ROOT / "models"))
DB_PATH = os.getenv("DB_PATH", str(ROOT / "data" / "live.sqlite"))
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")          # protects POST /api/track when set
LIVE_DISCOVERY = os.getenv("LIVE_DISCOVERY", "1") == "1"      # on by default; LIVE_DISCOVERY=0 turns it off
MAX_REPLAYS = 20
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = Predictor(MODELS_DIR)
    app.state.board = MatchBoard(DB_PATH)
    app.state.poller = LivePoller(app.state.board, app.state.predictor)
    app.state.replays = {}
    bg = []
    if LIVE_DISCOVERY:
        bg.append(asyncio.create_task(app.state.poller.discovery_loop()))
    yield
    for t in bg + list(app.state.replays.values()):
        t.cancel()
    await app.state.poller.close()


app = FastAPI(title="T20 win probability", lifespan=lifespan)


# ---------------------------------------------------------------- replays
async def _run_replay(app: FastAPI, match_id: str, rate: float):
    key = f"replay-{match_id}"
    meta = {**rp.match_meta(MODELS_DIR, match_id), "source": "replay"}
    meta.pop("_team1_full", None)
    board: MatchBoard = app.state.board
    m = board.ensure(key, meta, persist=False)
    m["ticks"].clear()
    await board.set_status(key, "replaying")
    seq = 0
    try:
        states = list(rp.replay_states(MODELS_DIR, DATA_DIR, match_id))
    except Exception as e:                       # never leave the page stuck on "replaying"
        log.exception("replay %s failed", match_id)
        await board.set_status(key, f"replay failed: {e}")
        return
    # opening state of each innings so the chart starts at the first ball
    opening = {}
    for st in states:
        opening.setdefault(st["innings"], {"innings": st["innings"], "bat_team": st["bat_team"], "score": 0,
                                           "wickets": 0, "balls": 0, "target": st["target"]})
    prev_inn = None
    for st in states:
        if st["innings"] != prev_inn:
            await board.publish(key, make_tick(meta, app.state.predictor, opening[st["innings"]], seq)); seq += 1
            prev_inn = st["innings"]
        await board.publish(key, make_tick(meta, app.state.predictor, st, seq)); seq += 1
        if rate > 0:
            await asyncio.sleep(1.0 / rate)
    await board.set_status(key, f"finished — {meta.get('winner_name') or 'no result'} won")


@app.post("/api/replay/{match_id}")
async def start_replay(match_id: str = Path_(..., pattern=r"^[0-9]{1,12}$"), rate: float = Query(6.0, ge=0, le=200)):
    try:
        rp.match_meta(MODELS_DIR, match_id)
        rp.check_data(MODELS_DIR, DATA_DIR, match_id)
    except KeyError:
        raise HTTPException(404, "unknown match id")
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    key = f"replay-{match_id}"
    tasks = app.state.replays
    if key in tasks and not tasks[key].done():
        return {"key": key, "already_running": True}
    running = [k for k, t in tasks.items() if not t.done()]
    if len(running) >= MAX_REPLAYS:
        raise HTTPException(429, "too many replays running")
    tasks[key] = asyncio.create_task(_run_replay(app, match_id, rate))
    await asyncio.sleep(0)
    return {"key": key, "already_running": False}


@app.get("/api/replays")
def list_replays(limit: int = Query(40, ge=1, le=200), season: int | None = None,
                 comp: str | None = Query(None, pattern=r"^[a-z0-9]{2,8}$")):
    return rp.list_replays(MODELS_DIR, limit, season, comp)


@app.get("/api/competitions")
def competitions():
    return rp.competitions(MODELS_DIR)


# ---------------------------------------------------------------- live / board
@app.post("/api/track")
async def track(url: str, x_admin_token: str = Header(default="")):
    """Manually start tracking a Cricbuzz match page, e.g. https://www.cricbuzz.com/live-cricket-scores/123456/slug"""
    if ADMIN_TOKEN and x_admin_token != ADMIN_TOKEN:
        raise HTTPException(401, "admin token required")
    u = urlparse(url)
    parts = u.path.strip("/").split("/")
    if u.hostname not in ("www.cricbuzz.com", "cricbuzz.com") or len(parts) < 2 or parts[0] != "live-cricket-scores" \
            or not parts[1].isdigit():
        raise HTTPException(400, "expected a https://www.cricbuzz.com/live-cricket-scores/<id>/<slug> URL")
    return {"key": app.state.poller.track(parts[1], parts[2] if len(parts) > 2 else "x")}


@app.get("/api/matches")
def matches():
    return app.state.board.summary()


@app.get("/api/match/{key}")
def match(key: str):
    m = app.state.board.matches.get(key)
    if not m:
        raise HTTPException(404, "unknown match")
    return {"key": key, "meta": m["meta"], "status": m.get("status", ""), "ticks": m["ticks"]}


@app.get("/api/compare/{key}")
def compare(key: str):
    """CSV of this model vs Cricbuzz's own win probability (team1), for every ball where Cricbuzz's number was captured."""
    import csv, io
    m = app.state.board.matches.get(key)
    if not m:
        raise HTTPException(404, "unknown match")
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["seq", "innings", "over", "ball", "score", "wickets", "legal_balls", "model_team1_pct", "cricbuzz_team1_pct", "gap_points"])
    for t in m["ticks"]:
        if t.get("cb") is not None:
            mine, cb = t["p_team1"] * 100, t["cb"] * 100
            w.writerow([t["seq"], t["innings"], t.get("over"), t.get("ball"), t["score"], t["wickets"], t["balls"],
                        round(mine, 1), round(cb, 1), round(mine - cb, 1)])
    safe = "".join(ch for ch in key if ch.isalnum() or ch in "-_")
    return Response(out.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{safe}-comparison.csv"'})


@app.get("/api/stream/{key}")
async def stream(key: str):
    board: MatchBoard = app.state.board
    if key not in board.matches:
        raise HTTPException(404, "unknown match")

    async def gen():
        q = board.subscribe(key)
        try:
            m = board.matches[key]
            yield f"event: history\ndata: {json.dumps({'meta': m['meta'], 'status': m.get('status', ''), 'ticks': m['ticks']})}\n\n"
            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=15)
                    yield f"event: {msg['type']}\ndata: {json.dumps(msg)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            board.unsubscribe(key, q)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/health")
def health():
    now = int(time.time() * 1000)
    live = []
    for key, m in app.state.board.matches.items():
        if m["meta"].get("source") == "live":
            last = m.get("last_tick_ts")
            live.append({"key": key, "status": m.get("status"), "seconds_since_last_ball": (now - last) // 1000 if last else None,
                         "poll_errors": app.state.poller.errors.get(key, 0)})
    return {"ok": True, "model_par": app.state.predictor.global_par, "as_of_year": app.state.predictor.as_of_year,
            "competition_par": app.state.predictor.comp_par,
            "replay_data": sorted(find_sources(rp.data_root(DATA_DIR))),   # competitions whose zips or unzipped folders are found
            "discovery": LIVE_DISCOVERY, "live": live}


@app.get("/api/model")
def model_info():
    p = Path(MODELS_DIR) / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else {}


app.mount("/", StaticFiles(directory=str(ROOT / "web"), html=True), name="web")
