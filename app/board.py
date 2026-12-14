"""Match board: holds each match's tick history and fans new ticks out to SSE subscribers.

Live matches are also persisted to SQLite so a server restart doesn't lose the chart.
Replays are kept in memory only.
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from pathlib import Path

from app.model import Predictor


def make_tick(meta: dict, predictor: Predictor, st: dict, seq: int) -> dict:
    """State -> tick with win probability expressed for team1 (and for the batting side)."""
    pred = predictor.predict(st["innings"], st["score"], st["wickets"], st["balls"], st.get("target"), meta.get("ctx"),
                             bat_is_team1=st["bat_team"] == meta["team1"])
    p_team1 = pred.p_bat if st["bat_team"] == meta["team1"] else 1.0 - pred.p_bat
    return {
        "seq": seq, "innings": st["innings"], "over": st.get("over"), "ball": st.get("ball_in_over"),
        "legal": st.get("legal", True), "runs": st.get("runs_on_ball"), "wicket": st.get("wicket", False),
        "score": st["score"], "wickets": st["wickets"], "balls": st["balls"], "target": st.get("target"),
        "bat_team": st["bat_team"], "batter": st.get("batter"), "bowler": st.get("bowler"),
        "p_bat": round(pred.p_bat, 4), "p_team1": round(p_team1, 4), "reliability": pred.reliability,
        "x": (st["innings"] - 1) * 120 + st["balls"],
        "exact": st.get("exact", True), "note": st.get("note"), "ts": int(time.time() * 1000),
        "cb": None if st.get("cb_p_team1") is None else round(st["cb_p_team1"] / 100, 4),   # Cricbuzz's own number, for comparison
    }


class MatchBoard:
    def __init__(self, db_path: str | Path | None = None):
        self.matches: dict[str, dict] = {}
        self.db = None
        if db_path:
            self.db = sqlite3.connect(str(db_path), check_same_thread=False)
            self.db.execute("CREATE TABLE IF NOT EXISTS matches(key TEXT PRIMARY KEY, meta TEXT)")
            self.db.execute("CREATE TABLE IF NOT EXISTS ticks(key TEXT, seq INTEGER, tick TEXT, PRIMARY KEY(key, seq))")
            self.db.commit()
            self._restore()

    def _restore(self):
        for key, meta in self.db.execute("SELECT key, meta FROM matches"):
            ticks = [json.loads(t) for (t,) in self.db.execute("SELECT tick FROM ticks WHERE key=? ORDER BY seq", (key,))]
            self.matches[key] = {"meta": json.loads(meta), "ticks": ticks, "subs": set(), "status": "restored"}

    def ensure(self, key: str, meta: dict, persist: bool = False) -> dict:
        m = self.matches.get(key)
        if m is None:
            m = self.matches[key] = {"meta": meta, "ticks": [], "subs": set(), "status": meta.get("status", "")}
            if persist and self.db:
                self.db.execute("INSERT OR REPLACE INTO matches VALUES(?,?)", (key, json.dumps(meta)))
                self.db.commit()
        else:
            m["meta"].update(meta)
        m["persist"] = persist
        return m

    def next_seq(self, key: str) -> int:
        t = self.matches[key]["ticks"]
        return (t[-1]["seq"] + 1) if t else 0

    async def publish(self, key: str, tick: dict):
        m = self.matches[key]
        m["ticks"].append(tick)
        m["last_tick_ts"] = tick["ts"]
        if m.get("persist") and self.db:
            self.db.execute("INSERT OR REPLACE INTO ticks VALUES(?,?,?)", (key, tick["seq"], json.dumps(tick)))
            self.db.commit()
        await self._fan_out(m, {"type": "tick", "tick": tick})

    async def set_status(self, key: str, status: str, **extra):
        m = self.matches[key]
        m["status"] = status
        m["meta"].update(extra)
        await self._fan_out(m, {"type": "status", "status": status, "meta": m["meta"]})

    @staticmethod
    async def _fan_out(m: dict, msg: dict):
        for q in list(m["subs"]):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:   # a stuck client must not block everyone else
                m["subs"].discard(q)

    def subscribe(self, key: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=500)
        self.matches[key]["subs"].add(q)
        return q

    def unsubscribe(self, key: str, q: asyncio.Queue):
        if key in self.matches:
            self.matches[key]["subs"].discard(q)

    def summary(self) -> list[dict]:
        out = []
        for key, m in self.matches.items():
            last = m["ticks"][-1] if m["ticks"] else None
            out.append({"key": key, "meta": m["meta"], "status": m.get("status", ""), "ticks": len(m["ticks"]),
                        "last": ({k: last[k] for k in ("innings", "score", "wickets", "balls", "p_team1", "reliability", "ts")}
                                 if last else None)})
        return out
