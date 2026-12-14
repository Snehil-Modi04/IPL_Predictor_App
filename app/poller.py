"""Live poller: one task per live match, polite request rate, parse checks, backoff.

Etiquette: one request per match every POLL_SECONDS (default 12 s), a browser-like
User-Agent that identifies the project, no parallel hammering, exponential backoff
on errors. For personal / academic use; do not republish Cricbuzz data commercially.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re

import httpx

from app.board import MatchBoard, make_tick
from app.model import Predictor, detect_competition
from app.scraper import BallTracker, PageSnapshot, ParseError, parse_page

log = logging.getLogger("poller")
BASE = "https://www.cricbuzz.com"
POLL_SECONDS = float(os.getenv("POLL_SECONDS", "12"))
DISCOVERY_SECONDS = float(os.getenv("DISCOVERY_SECONDS", "300"))
MAX_TRACKED = int(os.getenv("MAX_TRACKED", "6"))
UA = os.getenv("SCRAPER_UA", "ipl-predictor/0.1 (personal project; polite polling)")
NOT_LIVE = {"complete", "upcoming", "preview", "abandon", "abandoned", "no result"}
LINK_RE = re.compile(r"/live-cricket-scores/(\d+)/([a-z0-9-]+)")


def sanity_problems(prev: PageSnapshot | None, cur: PageSnapshot) -> list[str]:
    """Cheap invariants; a failure usually means the page layout changed or bad data."""
    p = []
    if cur.wickets is not None and not 0 <= cur.wickets <= 10:
        p.append(f"wickets out of range: {cur.wickets}")
    if cur.legal_balls is not None and cur.format == "T20" and not 0 <= cur.legal_balls <= 120:
        p.append(f"legal balls out of range: {cur.legal_balls}")
    if cur.score is not None and cur.score < 0:
        p.append("negative score")
    if prev and prev.innings == cur.innings and cur.score is not None and prev.score is not None:
        if cur.legal_balls is not None and prev.legal_balls is not None and cur.legal_balls < prev.legal_balls:
            p.append("balls went backwards")
    return p


class LivePoller:
    def __init__(self, board: MatchBoard, predictor: Predictor, client: httpx.AsyncClient | None = None):
        self.board, self.predictor = board, predictor
        self.client = client or httpx.AsyncClient(headers={"User-Agent": UA}, timeout=20, follow_redirects=True)
        self.tasks: dict[str, asyncio.Task] = {}
        self.errors: dict[str, int] = {}
        self.finished: set[str] = set()      # match ids seen as complete/abandoned: not fetched again

    # ---- discovery -------------------------------------------------------
    async def fetch_html(self, path_or_url: str) -> str:
        url = path_or_url if path_or_url.startswith("http") else BASE + path_or_url
        r = await self.client.get(url)
        r.raise_for_status()
        return r.text

    async def discover_once(self) -> list[str]:
        """Find live T20 matches on the live-scores page and start tracking them."""
        html = await self.fetch_html("/cricket-match/live-scores")
        found = {}
        for mid, slug in LINK_RE.findall(html):
            found.setdefault(mid, slug)
        started = []
        for mid, slug in found.items():
            key = f"live-{mid}"
            if key in self.tasks or mid in self.finished or len(self.tasks) >= MAX_TRACKED:
                continue
            try:
                snap = parse_page(await self.fetch_html(f"/live-cricket-scores/{mid}/{slug}"))
            except (ParseError, httpx.HTTPError) as e:
                log.warning("discovery: skip %s (%s)", mid, e)
                continue
            if snap.format == "T20" and snap.state.lower() not in NOT_LIVE and snap.legal_balls is not None:
                self.track(mid, slug)
                started.append(key)
            elif snap.state.lower() in ("complete", "abandon", "abandoned", "no result") or snap.format != "T20":
                self.finished.add(mid)       # finished, or not a T20: skip it in later rounds
            await asyncio.sleep(1.0)   # be gentle between page fetches
        return started

    async def discovery_loop(self):
        while True:
            try:
                await self.discover_once()
            except Exception as e:      # discovery must never die
                log.warning("discovery failed: %s", e)
            await asyncio.sleep(DISCOVERY_SECONDS)

    # ---- per-match polling ----------------------------------------------
    def track(self, match_id: str | int, slug: str = "x") -> str:
        key = f"live-{match_id}"
        if key not in self.tasks or self.tasks[key].done():
            self.tasks[key] = asyncio.create_task(self._poll_match(str(match_id), slug, key))
        return key

    async def _poll_match(self, mid: str, slug: str, key: str):
        tracker, prev, delay, started = BallTracker(), None, POLL_SECONDS, False
        while True:
            try:
                snap = parse_page(await self.fetch_html(f"/live-cricket-scores/{mid}/{slug}"))
                problems = sanity_problems(prev, snap)
                if problems:
                    raise ParseError("; ".join(problems))
                self.errors[key] = 0
                delay = POLL_SECONDS
                comp = detect_competition(snap.series_name, snap.match_type)
                ctx = self.predictor.context(comp, snap.venue, snap.year, snap.team1_name, snap.team2_name)
                meta = {"match_id": int(mid), "team1": snap.team1, "team2": snap.team2,
                        "team1_name": snap.team1_name, "team2_name": snap.team2_name, "venue": snap.venue,
                        "source": "live", "format": snap.format, "day_night": snap.day_night,
                        "series": snap.series_name, "comp": ctx["comp"], "ctx": ctx,
                        "note": (None if ctx["known"] else "competition not in the training data; using the all-T20 average")
                                or (None if ctx["elo_known"] else "team strength unknown for one or both sides; they are treated as equal"),
                        "toss": f"{snap.toss_winner} chose to {snap.toss_decision}" if snap.toss_winner else None}
                self.board.ensure(key, meta, persist=True)
                await self.board.set_status(key, snap.status or snap.state)
                await self._emit(key, snap, tracker, first=not started)
                started, prev = True, snap
                if snap.state.lower() == "complete":
                    log.info("%s complete; stopping poller", key)
                    return
            except asyncio.CancelledError:
                raise
            except Exception as e:
                n = self.errors[key] = self.errors.get(key, 0) + 1
                log.warning("%s poll error #%d: %s", key, n, e)
                if key in self.board.matches and n in (3, 10):
                    await self.board.set_status(key, f"data source problem ({n} failed polls)")
                delay = min(POLL_SECONDS * (2 ** min(n, 4)), 120)
            await asyncio.sleep(delay)

    async def _emit(self, key: str, snap: PageSnapshot, tracker: BallTracker, first: bool):
        if snap.innings is None or snap.score is None or snap.legal_balls is None:
            return
        target = snap.target
        if snap.innings == 2 and target is None and 1 in snap.innings_scores:
            target = snap.innings_scores[1] + 1
        if snap.innings == 2 and target is None:
            return
        base = {"innings": snap.innings, "bat_team": snap.bat_team, "target": target}
        new_innings = snap.innings not in tracker.prev
        if first or new_innings:   # the chart starts where we first see the match / each innings
            st = {**base, "score": snap.score, "wickets": snap.wickets or 0, "balls": snap.legal_balls,
                  "note": "tracking started here" if first else f"innings {snap.innings} started"}
            if first:
                st["cb_p_team1"] = snap.cb_p_team1
            await self.board.publish(key, make_tick(self.board.matches[key]["meta"], self.predictor, st,
                                                    self.board.next_seq(key)))
        events = tracker.update(snap)
        for i, ev in enumerate(events):
            st = {**base, "score": ev.score, "wickets": ev.wickets, "balls": ev.legal_balls, "over": ev.over,
                  "ball_in_over": ev.ball_in_over, "runs_on_ball": ev.runs, "legal": ev.legal, "wicket": ev.wicket,
                  "batter": ev.batter, "bowler": ev.bowler, "exact": ev.exact, "note": ev.note}
            if i == len(events) - 1:       # the page shows one number: it belongs to the newest ball of this poll only
                st["cb_p_team1"] = snap.cb_p_team1
            await self.board.publish(key, make_tick(self.board.matches[key]["meta"], self.predictor, st,
                                                    self.board.next_seq(key)))

    async def close(self):
        for t in self.tasks.values():
            t.cancel()
        await self.client.aclose()
