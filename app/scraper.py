"""Cricbuzz match-page scraper.

Cricbuzz match pages are Next.js pages. The match state is embedded in the page
as JSON inside `self.__next_f.push([1, "..."])` script chunks, so we parse that
JSON rather than the visible HTML (class names change often; the JSON keys have
been much steadier).

Two layers:
  parse_page(html)      -> PageSnapshot   (pure function, tested on saved pages)
  BallTracker.update()  -> list[BallEvent] (diffs consecutive snapshots)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from typing import Optional

_PUSH_RE = re.compile(r'self\.__next_f\.push\(\[1,"(.*?)"\]\)', re.S)
_DECODER = json.JSONDecoder()


class ParseError(Exception):
    """The page did not contain the data we expect (layout probably changed)."""


# --------------------------------------------------------------------------- #
# Layer 1: page -> snapshot
# --------------------------------------------------------------------------- #

def extract_rsc_text(html: str) -> str:
    chunks = _PUSH_RE.findall(html)
    if not chunks:
        raise ParseError("no __next_f chunks found; page layout changed?")
    parts = []
    for c in chunks:
        try:
            parts.append(json.loads('"' + c + '"'))
        except json.JSONDecodeError:
            continue
    return "".join(parts)


def _object_after(text: str, key: str, must_have: str | None = None) -> Optional[dict]:
    """Decode the first JSON object that follows `"key":` (optionally requiring a field)."""
    needle = f'"{key}":'
    i = text.find(needle)
    while i != -1:
        try:
            obj, _ = _DECODER.raw_decode(text[i + len(needle):])
            if isinstance(obj, dict) and (must_have is None or must_have in obj):
                return obj
        except json.JSONDecodeError:
            pass
        i = text.find(needle, i + 1)
    return None


def _undef(v):
    return None if v in ("$undefined", "", None) else v


@dataclass
class PageSnapshot:
    match_id: int
    state: str                   # Upcoming / Preview / In Progress / Complete ...
    status: str                  # human-readable status line
    format: str                  # T20 / ODI / TEST
    day_night: Optional[bool]
    venue: Optional[str]
    city: Optional[str]
    team1: Optional[str]         # short names
    team2: Optional[str]
    toss_winner: Optional[str]
    toss_decision: Optional[str]
    start_ts_ms: Optional[int]
    innings: Optional[int]
    bat_team: Optional[str]
    bowl_team: Optional[str]
    score: Optional[int]
    wickets: Optional[int]
    legal_balls: Optional[int]   # balls bowled this innings (legal deliveries)
    target: Optional[int]
    crr: Optional[float]
    rrr: Optional[float]
    striker_id: Optional[int] = None
    striker: Optional[str] = None
    non_striker_id: Optional[int] = None
    bowler_id: Optional[int] = None
    bowler: Optional[str] = None
    last_ts_ms: Optional[int] = None
    innings_scores: dict = field(default_factory=dict)  # innings id -> score so far
    commentary: list = field(default_factory=list)  # ball-level commentary items
    series_name: Optional[str] = None   # e.g. "Indian Premier League 2026" / "Bangladesh tour of South Africa, 2026"
    match_type: Optional[str] = None    # Cricbuzz: "International" / "League" / ...
    year: Optional[int] = None
    team1_name: Optional[str] = None    # full names, for display
    team2_name: Optional[str] = None
    cb_p_team1: Optional[float] = None   # Cricbuzz's own win probability for team1, 0-100 (None if the page has none)

    def to_dict(self):
        return asdict(self)


def _overs_to_balls(overs: float) -> int:
    whole = int(overs)
    return whole * 6 + int(round((overs - whole) * 10))


def cricbuzz_win_percent(text: str, team1_short: str | None, team2_short: str | None) -> Optional[float]:
    """Cricbuzz's displayed win probability for team1, from the page's `winProbability` object.
    Returns None unless the two percentages are sane and the team names match the match header."""
    wp = _object_after(text, "winProbability", "team1")
    if not wp:
        return None
    a, b = wp.get("team1") or {}, wp.get("team2") or {}
    try:
        pa, pb = float(a["percent"]), float(b["percent"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (0 <= pa <= 100 and 0 <= pb <= 100):
        return None
    if a.get("shortName") == team1_short and b.get("shortName") == team2_short:
        return pa
    if a.get("shortName") == team2_short and b.get("shortName") == team1_short:
        return pb
    return None


def parse_page(html: str) -> PageSnapshot:
    text = extract_rsc_text(html)
    header = _object_after(text, "matchHeader", "matchId")
    if header is None:
        raise ParseError("matchHeader not found")
    ms = _object_after(text, "miniscore", "inningsId") or {}

    team1 = (header.get("team1") or {}).get("shortName")
    team2 = (header.get("team2") or {}).get("shortName")
    toss = header.get("tossResults") or {}
    venue = header.get("venue") or {}

    score_obj = ms.get("matchScoreDetails") or {}
    innings_list = score_obj.get("inningsScoreList") or []
    cur = None
    for inn in innings_list:
        if inn.get("inningsId") == ms.get("inningsId"):
            cur = inn
    if cur is None and innings_list:
        cur = innings_list[-1]

    legal_balls = None
    if cur is not None:
        legal_balls = cur.get("ballNbr")
        if legal_balls is None and cur.get("overs") is not None:
            legal_balls = _overs_to_balls(float(cur["overs"]))

    bat = ms.get("batTeam") or {}
    score = bat.get("teamScore", cur.get("score") if cur else None)
    wkts = bat.get("teamWkts", cur.get("wickets") if cur else None)

    bat_name = cur.get("batTeamName") if cur else None
    bowl_name = None
    if bat_name and team1 and team2:
        bowl_name = team2 if bat_name == team1 else team1

    target = _undef(ms.get("target"))
    rrr = ms.get("requiredRunRate")
    st = _undef(ms.get("batsmanStriker")) or {}
    nst = _undef(ms.get("batsmanNonStriker")) or {}
    bw = _undef(ms.get("bowlerStriker")) or {}

    return PageSnapshot(
        match_id=int(header["matchId"]),
        state=header.get("state", ""),
        status=header.get("status", ""),
        format=header.get("matchFormat", ""),
        day_night=header.get("dayNight"),
        venue=venue.get("name"),
        city=venue.get("city"),
        team1=team1, team2=team2,
        toss_winner=toss.get("tossWinnerName"),
        toss_decision=toss.get("decision"),
        start_ts_ms=header.get("matchStartTimestamp"),
        innings=ms.get("inningsId"),
        bat_team=bat_name, bowl_team=bowl_name,
        score=score, wickets=wkts, legal_balls=legal_balls,
        target=int(target) if target else None,
        crr=ms.get("currentRunRate"),
        rrr=rrr if rrr else None,
        striker_id=st.get("id"), striker=st.get("name"),
        non_striker_id=nst.get("id"),
        bowler_id=bw.get("id"), bowler=bw.get("name"),
        last_ts_ms=ms.get("timestamp"),
        innings_scores={i["inningsId"]: i["score"] for i in innings_list if "score" in i},
        commentary=_ball_commentary(text),
        series_name=header.get("seriesName"), match_type=header.get("matchType"), year=header.get("year"),
        team1_name=(header.get("team1") or {}).get("name"), team2_name=(header.get("team2") or {}).get("name"),
        cb_p_team1=cricbuzz_win_percent(text, team1, team2),
    )


def _ball_commentary(text: str) -> list[dict]:
    """Ball-by-ball commentary items (those with a numeric ballMetric)."""
    items, seen = [], set()
    for m in re.finditer(r'\{"matchId"', text):
        try:
            obj, _ = _DECODER.raw_decode(text[m.start():])
        except json.JSONDecodeError:
            continue
        bm = obj.get("ballMetric")
        if not isinstance(bm, (int, float)) or "commText" not in obj:
            continue
        bd = obj.get("batsmanDetails") or {}
        wd = obj.get("bowlerDetails") or {}
        if not bd.get("playerId"):
            continue  # duplicate/summary rows come with empty player ids
        key = (obj.get("inningsId"), bm)
        if key in seen:
            continue
        seen.add(key)
        events = obj.get("event") or []
        items.append({
            "innings": obj.get("inningsId"),
            "ball_metric": bm,
            "batter_id": bd.get("playerId"), "batter": bd.get("playerName"),
            "bowler_id": wd.get("playerId"), "bowler": wd.get("playerName"),
            "events": events if isinstance(events, list) else [events],
            "text": re.sub(r"<[^>]+>", "", obj["commText"]),
            "ts_ms": obj.get("timestamp"),
        })
    return items


# --------------------------------------------------------------------------- #
# Layer 2: snapshots -> balls
# --------------------------------------------------------------------------- #

@dataclass
class BallEvent:
    match_id: int
    innings: int
    legal_balls: int             # legal balls bowled in the innings AFTER this event
    over: int                    # 0-based over index
    ball_in_over: int            # 1..6 for a legal ball, 0 for extra with no legal ball
    runs: int                    # runs scored on this event (incl. extras)
    wicket: bool
    legal: bool                  # False for wide / no-ball
    score: int                   # innings score after event
    wickets: int                 # innings wickets after event
    exact: bool                  # False if we missed polls and merged several balls
    batter: Optional[str] = None
    bowler: Optional[str] = None
    note: Optional[str] = None

    def to_dict(self):
        return asdict(self)


class BallTracker:
    """Turns successive PageSnapshots of one match into ball events.

    A T20 ball takes ~30-40 s, so polling every 10-15 s sees every ball.
    If a poll gap swallows several balls we emit one merged event (exact=False)
    rather than inventing a split.
    """

    def __init__(self):
        self.prev: dict[int, tuple[int, int, int]] = {}  # innings -> (score, wkts, balls)

    def update(self, snap: PageSnapshot) -> list[BallEvent]:
        if snap.innings is None or snap.score is None or snap.legal_balls is None:
            return []
        inn = snap.innings
        cur = (snap.score, snap.wickets or 0, snap.legal_balls)
        prev = self.prev.get(inn)
        if prev is None:
            # First sight of this innings: just set the baseline.
            self.prev[inn] = cur
            return []
        if cur == prev:
            return []
        d_score, d_wk, d_balls = cur[0] - prev[0], cur[1] - prev[1], cur[2] - prev[2]
        if d_score < 0 or d_wk < 0 or d_balls < 0:
            # Data went backwards (scoring correction / bad parse): resync, emit nothing.
            self.prev[inn] = cur
            return []
        self.prev[inn] = cur

        by_metric = {round(c["ball_metric"], 1): c for c in snap.commentary if c["innings"] == inn}
        events: list[BallEvent] = []
        if d_balls == 0:
            # Runs/wicket without a legal ball: wide or no-ball.
            events.append(self._event(snap, inn, cur, d_score, d_wk > 0, False, True, by_metric))
        elif d_balls == 1:
            events.append(self._event(snap, inn, cur, d_score, d_wk > 0, True, True, by_metric))
        else:
            ev = self._event(snap, inn, cur, d_score, d_wk > 0, True, False, by_metric)
            ev.note = f"merged {d_balls} balls ({d_wk} wickets) after a polling gap"
            events.append(ev)
        return events

    @staticmethod
    def _event(snap, inn, cur, runs, wicket, legal, exact, by_metric) -> BallEvent:
        balls = cur[2]
        over = (balls - 1) // 6 if legal and balls > 0 else balls // 6
        bio = ((balls - 1) % 6) + 1 if legal and balls > 0 else 0
        metric = round(over + bio / 10.0, 1) if legal and balls > 0 else None
        c = by_metric.get(metric) if metric is not None else None
        return BallEvent(
            match_id=snap.match_id, innings=inn, legal_balls=balls, over=over,
            ball_in_over=bio, runs=runs, wicket=wicket, legal=legal,
            score=cur[0], wickets=cur[1], exact=exact,
            batter=(c or {}).get("batter") or snap.striker,
            bowler=(c or {}).get("bowler") or snap.bowler,
        )
