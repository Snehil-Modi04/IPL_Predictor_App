"""Loader tests: synthetic matches (no data needed) plus a spot check against a real match if the zips are present."""
from pathlib import Path

import pytest

from app.cricsheet import deliveries, find_sources, load_cricsheet, parse_match, read_match

ROOT = Path(__file__).resolve().parent.parent
CRICSHEET = ROOT / "data" / "cricsheet"
needs_data = pytest.mark.skipif(not list(CRICSHEET.glob("*_json.zip")), reason="Cricsheet zips not in data/cricsheet/")


def ball(total, **kw):
    d = {"batter": "A", "bowler": "X", "non_striker": "B", "runs": {"batter": total, "extras": 0, "total": total}}
    d.update(kw)
    return d


def match(first, second, outcome=None, overs=20, super_over=None, target_overs=20, gender="male"):
    inns = [{"team": "T1", "overs": [{"over": 0, "deliveries": first}]},
            {"team": "T2", "target": {"overs": target_overs, "runs": sum(b["runs"]["total"] for b in first) + 1},
             "overs": [{"over": 0, "deliveries": second}]}]
    if super_over:
        inns.append({"team": "T1", "super_over": True, "overs": [{"over": 0, "deliveries": super_over}]})
    return {"info": {"gender": gender, "overs": overs, "balls_per_over": 6, "dates": ["2025-05-01"],
                     "teams": ["T1", "T2"], "venue": "Test Ground",
                     "outcome": outcome or {"winner": "T1", "by": {"runs": 5}}}, "innings": inns}


def test_legal_balls_wides_and_wickets():
    first = [ball(1), ball(1, extras={"wides": 1}, runs={"batter": 0, "extras": 1, "total": 1}),
             ball(0, wickets=[{"player_out": "A", "kind": "bowled"}]), ball(4),
             ball(0, wickets=[{"player_out": "B", "kind": "retired hurt"}])]
    second = [ball(2), ball(0)]
    m, rows = parse_match(match(first, second), "1", "x")
    inn1 = [r for r in rows if r[1] == 1]
    # (match, innings, team, runs, wickets, legal, target)
    assert inn1[-1][3:6] == (6, 1, 4)            # wide is not legal; retired hurt is not a wicket
    assert inn1[1][5] == 1 and inn1[1][3] == 2   # state after the wide: same legal count, runs +1
    assert all(r[6] == 7 for r in rows if r[1] == 2)
    assert m["first_innings_runs"] == 6 and m["winner"] == "T1"


@pytest.mark.parametrize("kwargs", [
    {"outcome": {"result": "no result"}},
    {"outcome": {"result": "tie", "eliminator": "T1"}},
    {"outcome": {"winner": "T1", "by": {"runs": 3}, "method": "D/L"}},
    {"overs": 10},
    {"target_overs": 15},
    {"gender": "female"},
])
def test_unusable_matches_are_dropped(kwargs):
    assert parse_match(match([ball(1)], [ball(0)], **kwargs), "1", "x") is None


def test_super_over_innings_are_ignored():
    m, rows = parse_match(match([ball(1)], [ball(0)], super_over=[ball(6)]), "1", "x")
    assert {r[1] for r in rows} == {1, 2}


def test_deliveries_agree_with_parser():
    d = match([ball(1), ball(4, extras={"noballs": 1}, runs={"batter": 3, "extras": 1, "total": 4}), ball(6)], [ball(2)])
    _, rows = parse_match(d, "1", "x")
    ds = list(deliveries(d))
    assert [(x["innings"], x["score"], x["wickets"], x["balls"]) for x in ds] == [(r[1], r[3], r[4], r[5]) for r in rows]
    assert ds[1]["legal"] is False and ds[1]["ball_in_over"] == 1


@needs_data
def test_real_match_2016_ipl_final():
    root = CRICSHEET
    d = read_match(root, "ipl_male", "981019")
    m, rows = parse_match(d, "981019", "ipl")
    assert m["winner"] == "Sunrisers Hyderabad"
    assert (m["first_innings_runs"], m["second_innings_runs"]) == (208, 200)
    last1 = [r for r in rows if r[1] == 1][-1]
    assert last1[3:6] == (208, 7, 120)


@needs_data
def test_dedup_and_competition_audit():
    m, _, audit = load_cricsheet(CRICSHEET, with_balls=False)
    assert m.match_id.is_unique
    assert "t20s_male" in find_sources(CRICSHEET) and "ipl_male" in find_sources(CRICSHEET)
    assert {"ipl", "intl"} <= set(m.comp)
    # every usable IPL match has two innings and a winner among its teams
    ipl = m[m.comp == "ipl"]
    assert len(ipl) > 1000 and (ipl.first_innings_runs > 0).all()
    assert audit["icc_mens_t20_world_cup_male"]["duplicates_skipped"] > 0   # World Cup games also sit in the T20I file
