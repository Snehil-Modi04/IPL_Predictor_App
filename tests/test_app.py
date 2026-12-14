import asyncio
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.board import MatchBoard
from app.model import Predictor
from app.poller import LivePoller, sanity_problems
from app.scraper import BallTracker, parse_page

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = (ROOT / "tests" / "fixtures" / "ban_rsa_3rd_t20i.html").read_text(encoding="utf-8")
HAVE_DATA = bool(list((ROOT / "data" / "cricsheet").glob("*_json.zip")))
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="Cricsheet zips not in data/cricsheet/")
HAVE_MODEL = (ROOT / "models" / "winprob.joblib").exists() and (ROOT / "models" / "matches.csv").exists()
needs_model = pytest.mark.skipif(not HAVE_MODEL, reason="run python -m app.train first")


@pytest.fixture(scope="module")
def predictor():
    return Predictor(ROOT / "models")


# ----------------------------------------------------------------- model
@needs_model
def test_chase_probability_moves_the_right_way(predictor):
    # Same target, same overs; fewer wickets lost must not be worse for the chasing side.
    a = predictor.predict(2, 90, 2, 60, target=180).p_bat
    b = predictor.predict(2, 90, 6, 60, target=180).p_bat
    assert a > b
    # Needing fewer runs from the same balls is better.
    assert predictor.predict(2, 130, 3, 90, target=170).p_bat > predictor.predict(2, 100, 3, 90, target=170).p_bat


@needs_model
def test_terminal_states(predictor):
    assert predictor.predict(2, 181, 5, 100, target=180) .p_bat == 1.0
    assert predictor.predict(2, 150, 10, 100, target=180).p_bat == 0.0
    assert predictor.predict(2, 179, 6, 120, target=180).p_bat == 0.5      # tie
    assert predictor.predict(1, 0, 0, 0).p_bat == 0.5


@needs_model
def test_first_innings_is_capped_and_flagged(predictor):
    p = predictor.predict(1, 250, 1, 100)
    assert p.reliability == "low" and 0.10 <= p.p_bat <= 0.90


@needs_model
def test_context_known_unknown_and_venue(predictor):
    ipl = predictor.context("ipl", "Some Unseen Ground", 2026)
    assert ipl["known"] and ipl["impact_era"] == 1 and ipl["is_intl"] == 0 and ipl["venue_adj"] == 0.0
    assert predictor.context("intl")["is_intl"] == 1
    unk = predictor.context("not-a-league")
    assert unk["known"] is False and unk["par"] == pytest.approx(predictor.global_par)
    # an unknown competition is flagged as low reliability even in a chase
    assert predictor.predict(2, 90, 3, 60, target=170, ctx=unk).reliability == "low"
    assert predictor.predict(2, 90, 3, 60, target=170, ctx=ipl).reliability == "ok"


@needs_model
def test_higher_par_means_a_tougher_chase_looks_easier(predictor):
    # Needing 180 is a stiffer ask where par is 150 than where par is 200.
    low = {**predictor.context("intl"), "par": 150.0}
    high = {**predictor.context("intl"), "par": 200.0}
    assert predictor.predict(2, 60, 2, 48, target=180, ctx=high).p_bat > predictor.predict(2, 60, 2, 48, target=180, ctx=low).p_bat


def test_detect_competition():
    from app.model import detect_competition as d
    assert d("Indian Premier League 2026", "League") == "ipl"
    assert d("Big Bash League 2026-27") == "bbl"
    assert d("Women's Big Bash League 2026") is None
    assert d("Bangladesh tour of South Africa, 2026", "International") == "intl"
    assert d("ICC Men's T20 World Cup 2026") == "intl"
    assert d("Some Local Trophy", "Domestic") is None


@needs_model
def test_live_meta_carries_competition_context(predictor):
    async def go():
        board = MatchBoard(None)
        poller = LivePoller(board, predictor)
        snap = parse_page(FIXTURE)
        assert snap.series_name and snap.match_type == "International"
        from app.model import detect_competition
        ctx = predictor.context(detect_competition(snap.series_name, snap.match_type), snap.venue, snap.year)
        assert ctx["comp"] == "intl" and ctx["is_intl"] == 1
        board.ensure("live-2", {"team1": snap.team1, "team2": snap.team2, "source": "live", "ctx": ctx})
        await poller._emit("live-2", snap, BallTracker(), first=True)
        assert 0 < board.matches["live-2"]["ticks"][0]["p_bat"] < 1
        await poller.close()
    asyncio.run(go())


@needs_model
def test_innings2_requires_target(predictor):
    with pytest.raises(ValueError):
        predictor.predict(2, 10, 0, 6)


# ----------------------------------------------------------------- api
@needs_data
@needs_model
def test_replay_end_to_end_via_api():
    with TestClient(__import__("app.main", fromlist=["app"]).app) as c:
        comps = {x["code"] for x in c.get("/api/competitions").json()}
        assert {"ipl", "intl"} <= comps
        assert all(m["comp"] == "bbl" for m in c.get("/api/replays", params={"comp": "bbl", "limit": 5}).json())
        rid = c.get("/api/replays", params={"limit": 1}).json()[0]["match_id"]
        r = c.post(f"/api/replay/{rid}", params={"rate": 0})
        assert r.status_code == 200
        key = r.json()["key"]
        for _ in range(100):                      # wait for the replay task to finish
            d = c.get(f"/api/match/{key}").json()
            if d["status"].startswith("finished"):
                break
            time.sleep(0.1)
        assert d["status"].startswith("finished")
        t = d["ticks"]
        assert [x["seq"] for x in t] == list(range(len(t)))
        assert all(0.0 <= x["p_team1"] <= 1.0 for x in t)
        # the final tick must agree with the actual result
        winner = d["meta"]["winner"]
        assert (t[-1]["p_team1"] > 0.5) == (winner == d["meta"]["team1"])
        assert c.get("/api/health").json()["ok"] is True
        assert c.get("/api/match/nope").status_code == 404


@needs_model
def test_track_rejects_foreign_urls():
    with TestClient(__import__("app.main", fromlist=["app"]).app) as c:
        for bad in ("http://169.254.169.254/latest/meta-data", "https://evil.example/live-cricket-scores/1/x",
                    "https://www.cricbuzz.com/other/1/x", "https://www.cricbuzz.com/live-cricket-scores/abc/x"):
            assert c.post("/api/track", params={"url": bad}).status_code == 400


# ----------------------------------------------------------------- poller
@needs_model
def test_emit_publishes_start_tick_and_ball_ticks(predictor):
    async def go():
        board = MatchBoard(None)
        poller = LivePoller(board, predictor)
        snap = parse_page(FIXTURE)
        meta = {"team1": snap.team1, "team2": snap.team2, "source": "live"}
        board.ensure("live-1", meta)
        tracker = BallTracker()
        await poller._emit("live-1", snap, tracker, first=True)
        assert len(board.matches["live-1"]["ticks"]) == 1
        t0 = board.matches["live-1"]["ticks"][0]
        assert t0["bat_team"] == "BAN" and t0["balls"] == 31 and t0["innings"] == 1
        # next poll: one more ball, 4 runs
        d = snap.to_dict(); d.update(score=snap.score + 4, legal_balls=snap.legal_balls + 1, commentary=[])
        from app.scraper import PageSnapshot
        await poller._emit("live-1", PageSnapshot(**d), tracker, first=False)
        ticks = board.matches["live-1"]["ticks"]
        assert len(ticks) == 2 and ticks[1]["runs"] == 4 and ticks[1]["balls"] == 32
        assert ticks[1]["seq"] == 1
        await poller.close()
    asyncio.run(go())


@needs_model
def test_discovery_skips_finished_matches(predictor):
    page = '<a href="/live-cricket-scores/148019/ban-vs-rsa-3rd-t20i-sa-v-ban-2026">x</a>'

    def handler(req: httpx.Request):
        return httpx.Response(200, text=page if "cricket-match/live-scores" in req.url.path else FIXTURE)

    async def go():
        poller = LivePoller(MatchBoard(None), predictor, httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        assert await poller.discover_once() == []      # state == Complete, so not tracked
        await poller.close()
    asyncio.run(go())


def test_sanity_checks():
    snap = parse_page(FIXTURE)
    assert sanity_problems(None, snap) == []
    d = snap.to_dict(); d.update(wickets=11)
    from app.scraper import PageSnapshot
    assert sanity_problems(None, PageSnapshot(**d))
    d = snap.to_dict(); d.update(legal_balls=snap.legal_balls - 5)
    assert "balls went backwards" in sanity_problems(snap, PageSnapshot(**d))


@needs_model
def test_replay_without_data_fails_loudly(monkeypatch, tmp_path):
    import app.main as m
    monkeypatch.setattr(m, "DATA_DIR", str(tmp_path))
    with TestClient(m.app) as c:
        rid = c.get("/api/replays", params={"limit": 1}).json()[0]["match_id"]
        r = c.post(f"/api/replay/{rid}", params={"rate": 0})
        assert r.status_code == 503 and "zip" in r.json()["detail"]
        assert c.get("/api/health").json()["replay_data"] == []


@needs_model
def test_team_codes_never_clash_inside_a_match():
    import pandas as pd
    from app.replay import pair_codes, short
    m = pd.read_csv(ROOT / "models" / "matches.csv")
    pairs = [pair_codes(a, b) for a, b in zip(m.team1, m.team2)]
    assert all(a != b for a, b in pairs)
    assert pair_codes("Chittagong Vikings", "Comilla Victorians") == ("CHI", "COM")
    # national sides share one namespace, so those must be unique across all of them
    names = sorted(set(m[m.comp == "intl"].team1) | set(m[m.comp == "intl"].team2))
    codes = {}
    for n in names:
        codes.setdefault(short(n), []).append(n)
    assert not {c: v for c, v in codes.items() if len(v) > 1}
    assert short("India") == "IND" and short("Indonesia") == "IDN"


@needs_model
def test_replay_meta_has_full_names():
    with TestClient(__import__("app.main", fromlist=["app"]).app) as c:
        row = c.get("/api/replays", params={"comp": "ipl", "limit": 1}).json()[0]
        assert row["team1_name"] and len(row["team1_name"]) > len(row["team1"]) and row["winner_name"] in (row["team1_name"], row["team2_name"])


def test_scraper_reads_full_team_names():
    snap = parse_page(FIXTURE)
    assert {snap.team1_name, snap.team2_name} == {"Bangladesh", "South Africa"}


# ---------------------------------------------------------------- venue-name matching (Cricbuzz vs Cricsheet names)
def _predictor():
    from app.model import Predictor
    return Predictor("models")


def test_venue_renames_between_cricbuzz_and_cricsheet():
    P = _predictor()
    assert P.venue_lookup("Zayed Cricket Stadium") == P.venue_adj["sheikh zayed stadium, abu dhabi"]   # Cricbuzz wording
    assert P.venue_lookup("The Gabba") == P.venue_adj["brisbane cricket ground"]
    assert P.venue_lookup("Optus Stadium") == P.venue_adj["perth stadium"]


def test_every_stored_venue_still_finds_itself():
    P = _predictor()
    for k, v in P.venue_adj.items():
        assert P.venue_lookup(k) == v, k


def test_unknown_or_ambiguous_venue_gets_no_adjustment():
    P = _predictor()
    for name in ["Acharya Stadium", "MRC Cricket Oval", "Basin Reserve", "Some Brand New Stadium", "", None]:
        assert P.venue_lookup(name) == 0.0, name
    assert P.venue_match("Stadium")[0] is None        # only generic words: never guess


# ---------------------------------------------------------------- team strength (Elo)
def test_team_names_share_one_rating_across_renames():
    from app.teams import canon
    assert canon("Royal Challengers Bangalore") == canon("Royal Challengers Bengaluru")
    assert canon("Delhi Daredevils") == canon("Delhi Capitals")
    assert canon("  Mumbai   Indians ") == "mumbai indians"
    assert canon("Chennai Super Kings") != canon("Gujarat Titans")      # never merge different teams
    assert canon(None) is None and canon("") is None


def test_elo_is_computed_before_the_match_so_the_result_cannot_leak():
    import pandas as pd
    from app.train import add_elo
    base = {"match_id": [1, 2, 3], "date": ["2020-01-01", "2020-02-01", "2020-03-01"], "year": [2020] * 3,
            "team1": ["A", "A", "A"], "team2": ["B", "B", "B"]}
    a = add_elo(pd.DataFrame({**base, "winner": ["A", "A", "A"]}))[0]
    b = add_elo(pd.DataFrame({**base, "winner": ["B", "B", "B"]}))[0]
    assert a.elo_t1.iloc[0] == b.elo_t1.iloc[0] == 1500.0                # same before the first match, whoever wins it
    assert a.elo_t1.iloc[1] > 1500 > b.elo_t1.iloc[1]                    # the first result moves the second match's rating
    assert a.elo_t1.iloc[2] > a.elo_t1.iloc[1]


def test_stronger_batting_side_has_the_better_chance_from_the_same_state():
    P = _predictor()
    ctx = {**P.context("ilt20", None, 2026), "elo_team1": 1600.0, "elo_team2": 1400.0}
    strong = P.predict(1, 60, 1, 48, None, ctx, bat_is_team1=True).p_bat
    weak = P.predict(1, 60, 1, 48, None, ctx, bat_is_team1=False).p_bat
    assert strong > weak
    assert P.predict(2, 100, 3, 60, 170, ctx, bat_is_team1=True).p_bat > P.predict(2, 100, 3, 60, 170, ctx, bat_is_team1=False).p_bat


def test_unknown_team_counts_as_average_and_is_flagged():
    P = _predictor()
    ctx = P.context("ilt20", None, 2026, "Some Brand New Side", "Another Unknown XI")
    assert ctx["elo_team1"] == ctx["elo_team2"] == 1500.0 and ctx["elo_known"] is False
    assert P.predict(1, 60, 1, 48, None, ctx, bat_is_team1=True).p_bat == P.predict(1, 60, 1, 48, None, ctx, bat_is_team1=False).p_bat
