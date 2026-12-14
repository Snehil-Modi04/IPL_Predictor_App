"""Replay past men's T20 matches (from the Cricsheet zips) through the same tick pipeline as live matches.

The list of matches and the par each one is predicted against come from models/matches.csv (written by
training); only the one match being replayed is read from its zip.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from app.cricsheet import deliveries, read_match

SHORT = {
    # IPL
    "Mumbai Indians": "MI", "Chennai Super Kings": "CSK", "Kolkata Knight Riders": "KKR",
    "Royal Challengers Bengaluru": "RCB", "Royal Challengers Bangalore": "RCB",
    "Delhi Capitals": "DC", "Delhi Daredevils": "DD", "Punjab Kings": "PBKS", "Kings XI Punjab": "KXIP",
    "Rajasthan Royals": "RR", "Sunrisers Hyderabad": "SRH", "Deccan Chargers": "DCH",
    "Gujarat Titans": "GT", "Lucknow Super Giants": "LSG", "Gujarat Lions": "GL",
    "Rising Pune Supergiant": "RPS", "Rising Pune Supergiants": "RPS", "Pune Warriors": "PWI",
    "Kochi Tuskers Kerala": "KTK",
    # national sides whose initials would be misleading
    "Netherlands": "NED", "Papua New Guinea": "PNG", "United States of America": "USA",
    "United Arab Emirates": "UAE", "Hong Kong": "HK", "South Africa": "RSA", "New Zealand": "NZ",
    "West Indies": "WI", "Sri Lanka": "SL",
    # names whose 3-letter prefix would clash with another team (India/Indonesia, Malawi/Malaysia/Maldives...)
    "India": "IND", "Indonesia": "IDN", "Australia": "AUS", "Austria": "AUT", "Bahamas": "BAH", "Bahrain": "BHR",
    "Belgium": "BEL", "Belize": "BLZ", "Cambodia": "CAM", "Cameroon": "CMR", "Cayman Islands": "CAY",
    "Cook Islands": "COK", "Chile": "CHI", "China": "CHN", "Costa Rica": "CRC", "Czech Republic": "CZE",
    "Malawi": "MWI", "Malaysia": "MAS", "Maldives": "MDV", "Mali": "MLI", "Malta": "MLT", "Sierra Leone": "SLE",
}

COMP_NAMES = {
    "intl": "T20 internationals", "ipl": "IPL", "bbl": "Big Bash", "psl": "PSL", "cpl": "CPL",
    "sa20": "SA20", "bpl": "BPL", "ilt20": "ILT20", "mlc": "MLC", "lpl": "LPL", "blast": "T20 Blast",
}


def short(name: str) -> str:
    if name in SHORT:
        return SHORT[name]
    words = [w for w in name.split() if w[:1].isalpha()]
    if len(words) == 1:
        return words[0][:3].upper()
    return "".join(w[0] for w in words).upper()[:4]


def pair_codes(t1: str, t2: str) -> tuple[str, str]:
    """Codes for the two sides of one match; guaranteed different (e.g. Chittagong Vikings v Comilla
    Victorians are both 'CV' by initials)."""
    a, b = short(t1), short(t2)
    if a == b:
        a, b = t1.split()[0][:3].upper(), t2.split()[0][:3].upper()
        if a == b:
            a, b = t1[:4].upper(), t2[:4].upper()
    return a, b


@lru_cache(maxsize=2)
def _matches(models_dir: str) -> pd.DataFrame:
    m = pd.read_csv(Path(models_dir) / "matches.csv", dtype={"match_id": str})
    return m.sort_values(["date", "match_id"], ascending=[False, False]).reset_index(drop=True)


def competitions(models_dir: str) -> list[dict]:
    m = _matches(models_dir)
    return [{"code": c, "name": COMP_NAMES.get(c, c.upper()), "matches": int(n)}
            for c, n in m.groupby("comp").size().sort_values(ascending=False).items()]


def list_replays(models_dir: str, limit: int = 40, season: int | None = None, comp: str | None = None) -> list[dict]:
    m = _matches(models_dir)
    if comp:
        m = m[m.comp == comp]
    if season:
        m = m[m.year == season]
    out = []
    for r in m.head(limit).itertuples():
        c1, c2 = pair_codes(r.team1, r.team2)
        out.append({"match_id": r.match_id, "season": int(r.year), "date": r.date, "comp": r.comp,
                    "team1": c1, "team2": c2, "team1_name": r.team1, "team2_name": r.team2,
                    "venue": r.venue.title(), "winner": c1 if r.winner == r.team1 else c2, "winner_name": r.winner})
    return out


def _row(models_dir: str, match_id: str):
    m = _matches(models_dir)
    row = m[m.match_id == str(match_id)]
    if row.empty:
        raise KeyError(match_id)
    return row.iloc[0]


def match_meta(models_dir: str, match_id: str) -> dict:
    r = _row(models_dir, match_id)
    c1, c2 = pair_codes(r.team1, r.team2)
    return {"match_id": str(match_id), "team1": c1, "team2": c2, "team1_name": r.team1, "team2_name": r.team2,
            "venue": r.venue.title(), "date": r.date, "season": int(r.year), "comp": r.comp,
            "winner": c1 if r.winner == r.team1 else c2, "winner_name": r.winner,
            # the same par/venue adjustment training used for this match
            "ctx": {"par": float(r.par), "venue_adj": float(r.venue_adj), "is_intl": int(r.is_intl),
                    "impact_era": int(r.impact_era), "comp": r.comp, "known": True,
                    "elo_team1": float(r.elo_t1), "elo_team2": float(r.elo_t2), "elo_known": True},      # ratings before this match
            "_team1_full": r.team1}


def data_root(data_dir: str) -> Path:
    root = Path(data_dir) / "cricsheet"
    return root if root.exists() else Path(data_dir)


def check_data(models_dir: str, data_dir: str, match_id: str) -> None:
    """Raise FileNotFoundError with a plain-English message if this match's zip is not on disk."""
    r = _row(models_dir, match_id)
    from app.cricsheet import find_sources
    if r.src not in find_sources(data_root(data_dir)):
        raise FileNotFoundError(
            f"Replay data missing: put {r.src}_json.zip (unzipped, as downloaded) in {Path(data_dir) / 'cricsheet'} "
            "and restart the server. See data/README.txt.")


def replay_states(models_dir: str, data_dir: str, match_id: str):
    """Yield one state dict per delivery (after the delivery), in order."""
    r = _row(models_dir, match_id)
    d = read_match(data_root(data_dir), r.src, str(match_id))
    c1, c2 = pair_codes(r.team1, r.team2)
    code = {r.team1: c1, r.team2: c2}
    for st in deliveries(d):
        st["bat_team"] = code.get(st["bat_team"], short(st["bat_team"]))
        yield st
