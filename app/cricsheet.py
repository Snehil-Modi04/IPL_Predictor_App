"""Load Cricsheet ball-by-ball JSON (men's T20) into two tables.

    matches: one row per usable match (match_id, comp, date, year, venue, winner, first_innings_runs ...)
    balls:   one row per delivery in a normal innings 1 or 2 (state *after* that delivery)

A match is "usable" only if it is a plain 20-over contest with a winner: no result,
tie, D/L or reduced-overs game, no forfeit, exactly two normal innings. Super-over
innings are dropped. The same filters as the IPL-only model, so numbers stay comparable.

Zips can be given directly (data/cricsheet/*_json.zip) or as unpacked folders of *.json.
"""
from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import pandas as pd

# file stem -> short competition code
COMPETITIONS = {
    "t20s_male": "intl", "icc_mens_t20_world_cup_male": "intl",
    "ipl_male": "ipl", "bbl_male": "bbl", "psl_male": "psl", "cpl_male": "cpl",
    "sat_male": "sa20", "bpl_male": "bpl", "ilt_male": "ilt20", "mlc_male": "mlc",
    "lpl_male": "lpl", "ntb_male": "blast", "msl_male": "msl", "ctc_male": "csat20",
    "ssm_male": "smash", "npl_male": "npl",
}
# load order matters: the ICC World Cup matches also sit in t20s_male, first seen wins
ORDER = ["t20s_male", "icc_mens_t20_world_cup_male"] + [k for k in COMPETITIONS if k not in ("t20s_male", "icc_mens_t20_world_cup_male")]
NOT_A_WICKET = {"retired hurt", "retired not out"}


def venue_key(raw: str | None) -> str:
    return re.sub(r"\s+", " ", (raw or "unknown").strip().lower())


def parse_match(d: dict, match_id: str, comp: str, with_balls: bool = True):
    """Return (match_row, ball_rows) or None if the match is not usable."""
    info = d.get("info", {})
    if info.get("gender") != "male" or info.get("overs", 20) != 20 or info.get("balls_per_over", 6) != 6:
        return None
    out = info.get("outcome", {})
    if "result" in out or "method" in out or "winner" not in out:
        return None
    normal = [i for i in d.get("innings", []) if not i.get("super_over")]
    if len(normal) != 2 or out.get("eliminator"):      # eliminator = decided by bowl-out/super over
        return None
    rows, totals = [], []
    for k, inn in enumerate(normal, start=1):
        runs = wk = legal = 0
        target = None
        if k == 2:
            t = inn.get("target", {})
            if t.get("overs", 20) != 20:               # reduced chase
                return None
            target = t.get("runs", totals[0] + 1)
        for ov in inn.get("overs", []):
            for dl in ov["deliveries"]:
                runs += dl["runs"]["total"]
                ex = dl.get("extras", {})
                if "wides" not in ex and "noballs" not in ex:
                    legal += 1
                for w in dl.get("wickets", []):
                    if w.get("kind") not in NOT_A_WICKET:
                        wk += 1
                if with_balls:
                    rows.append((match_id, k, inn["team"], runs, min(wk, 10), legal, target))
        totals.append(runs)
        if k == 1 and legal == 0:
            return None
    date = info["dates"][0]
    match = {
        "match_id": match_id, "comp": comp, "date": date, "year": int(date[:4]),
        "venue": venue_key(info.get("venue")), "city": info.get("city"),
        "team1": normal[0]["team"], "team2": normal[1]["team"], "winner": out["winner"],
        "first_innings_runs": totals[0], "second_innings_runs": totals[1],
    }
    if match["winner"] not in (match["team1"], match["team2"]):
        return None
    return match, rows


def _iter_json(src: Path):
    if src.suffix == ".zip":
        with zipfile.ZipFile(src) as z:
            for name in z.namelist():
                if name.endswith(".json"):
                    yield Path(name).stem, json.load(io.TextIOWrapper(z.open(name), encoding="utf-8"))
    else:
        for p in sorted(src.glob("*.json")):
            yield p.stem, json.loads(p.read_text(encoding="utf-8"))


def find_sources(root: Path) -> dict[str, Path]:
    """Map competition file stem -> zip or folder under root."""
    found = {}
    for stem in ORDER:
        for cand in (root / f"{stem}_json.zip", root / f"{stem}_json", root / stem):
            if cand.exists():
                found[stem] = cand
                break
        else:                                          # uploads may carry a hash prefix: abcd1234-ipl_male_json.zip
            hits = sorted(root.glob(f"*{stem}_json.zip"))
            if hits:
                found[stem] = hits[0]
    return found


def load_cricsheet(root: Path, verbose: bool = False, with_balls: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Returns (matches, balls, audit). `audit` counts files seen vs matches kept per competition."""
    matches, balls, seen = [], [], set()
    audit = {}
    for stem, src in find_sources(root).items():
        comp = COMPETITIONS[stem]
        n_files = kept = dup = 0
        for mid, d in _iter_json(src):
            n_files += 1
            if mid in seen:
                dup += 1
                continue
            res = parse_match(d, mid, comp, with_balls)
            if res is None:
                continue
            seen.add(mid)
            m, r = res
            m["src"] = stem
            matches.append(m)
            balls.extend(r)
            kept += 1
        audit[stem] = {"files": n_files, "kept": kept, "duplicates_skipped": dup}
        if verbose:
            print(f"{stem:32s} files={n_files:5d} kept={kept:5d} dup={dup}")
    m = pd.DataFrame(matches).sort_values(["date", "match_id"]).reset_index(drop=True)
    b = pd.DataFrame(balls, columns=["match_id", "innings", "batting_team", "runs", "wickets", "balls", "target"])
    return m, b, audit


def read_match(root: Path, stem: str, match_id: str) -> dict:
    """Read one match's JSON straight from its zip (or folder) without parsing the rest."""
    src = find_sources(root).get(stem)
    if src is None:
        raise KeyError(stem)
    if src.suffix == ".zip":
        with zipfile.ZipFile(src) as z:
            with z.open(f"{match_id}.json") as f:
                return json.load(io.TextIOWrapper(f, encoding="utf-8"))
    return json.loads((src / f"{match_id}.json").read_text(encoding="utf-8"))


def deliveries(d: dict):
    """Yield one dict per delivery of the two normal innings: the state after it, plus who bowled etc."""
    normal = [i for i in d["innings"] if not i.get("super_over")][:2]
    first_total = 0
    for k, inn in enumerate(normal, start=1):
        runs = wk = legal = 0
        target = inn.get("target", {}).get("runs", first_total + 1) if k == 2 else None
        for ov in inn.get("overs", []):
            ball_in_over = 0
            for dl in ov["deliveries"]:
                runs += dl["runs"]["total"]
                ex = dl.get("extras", {})
                is_legal = "wides" not in ex and "noballs" not in ex
                legal += is_legal
                ball_in_over += is_legal
                out = [w for w in dl.get("wickets", []) if w.get("kind") not in NOT_A_WICKET]
                wk += len(out)
                yield {"innings": k, "bat_team": inn["team"], "over": ov["over"], "ball_in_over": ball_in_over,
                       "runs_on_ball": dl["runs"]["total"], "legal": is_legal, "wicket": bool(out),
                       "score": runs, "wickets": min(wk, 10), "balls": legal, "target": target,
                       "batter": dl.get("batter"), "bowler": dl.get("bowler")}
        if k == 1:
            first_total = runs
