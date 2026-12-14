from pathlib import Path

import pytest

from app.scraper import BallTracker, ParseError, PageSnapshot, parse_page

FIXTURE = Path(__file__).parent / "fixtures" / "ban_rsa_3rd_t20i.html"


@pytest.fixture(scope="module")
def snap() -> PageSnapshot:
    return parse_page(FIXTURE.read_text(encoding="utf-8"))


def test_header_fields(snap):
    assert snap.match_id == 148019
    assert snap.format == "T20"
    assert snap.state == "Complete"
    assert snap.team1 == "RSA" and snap.team2 == "BAN"
    assert snap.venue == "SuperSport Park"
    assert snap.toss_winner == "South Africa" and snap.toss_decision == "Bowling"
    assert snap.day_night is False


def test_score_state(snap):
    # Rain-abandoned innings: BAN 32/5 after 5.1 overs = 31 legal balls.
    assert snap.innings == 1
    assert snap.bat_team == "BAN" and snap.bowl_team == "RSA"
    assert (snap.score, snap.wickets, snap.legal_balls) == (32, 5, 31)
    assert snap.target is None
    assert snap.striker == "Litton Das"
    assert snap.bowler == "Eathan Bosch"


def test_ball_commentary_extracted(snap):
    metrics = {c["ball_metric"] for c in snap.commentary}
    assert 5.1 in metrics and 4.6 in metrics
    wicket = next(c for c in snap.commentary if c["ball_metric"] == 4.6)
    assert "wicket" in wicket["events"]
    assert wicket["bowler"] == "Tiaan van Vuuren"
    assert "<b>" not in wicket["text"]


def test_parse_error_on_foreign_page():
    with pytest.raises(ParseError):
        parse_page("<html><body>nothing here</body></html>")


def _snap(base: PageSnapshot, **kw) -> PageSnapshot:
    d = base.to_dict()
    d.update(kw)
    return PageSnapshot(**d)


def test_tracker_first_sight_is_baseline(snap):
    t = BallTracker()
    assert t.update(snap) == []


def test_tracker_single_ball_and_wicket(snap):
    t = BallTracker()
    base = _snap(snap, score=100, wickets=3, legal_balls=60, commentary=[])
    t.update(base)
    ev = t.update(_snap(base, score=104, legal_balls=61))
    assert len(ev) == 1 and ev[0].runs == 4 and ev[0].legal and ev[0].exact
    assert (ev[0].over, ev[0].ball_in_over) == (10, 1)
    ev = t.update(_snap(base, score=104, wickets=4, legal_balls=62))
    assert ev[0].wicket and ev[0].runs == 0


def test_tracker_wide_has_no_legal_ball(snap):
    t = BallTracker()
    base = _snap(snap, score=50, wickets=1, legal_balls=30, commentary=[])
    t.update(base)
    ev = t.update(_snap(base, score=51))
    assert len(ev) == 1 and not ev[0].legal and ev[0].runs == 1 and ev[0].legal_balls == 30


def test_tracker_polling_gap_is_merged_not_invented(snap):
    t = BallTracker()
    base = _snap(snap, score=50, wickets=1, legal_balls=30, commentary=[])
    t.update(base)
    ev = t.update(_snap(base, score=62, wickets=2, legal_balls=33))
    assert len(ev) == 1 and not ev[0].exact and ev[0].runs == 12 and "merged 3" in ev[0].note


def test_tracker_ignores_backwards_data(snap):
    t = BallTracker()
    base = _snap(snap, score=50, wickets=1, legal_balls=30, commentary=[])
    t.update(base)
    assert t.update(_snap(base, score=45, legal_balls=29)) == []
    # and resyncs to the new baseline
    ev = t.update(_snap(base, score=46, legal_balls=30))
    assert len(ev) == 1 and ev[0].runs == 1


def test_tracker_innings_are_independent(snap):
    t = BallTracker()
    t.update(_snap(snap, innings=1, score=150, wickets=6, legal_balls=120, commentary=[]))
    assert t.update(_snap(snap, innings=2, score=0, wickets=0, legal_balls=0, commentary=[])) == []
    ev = t.update(_snap(snap, innings=2, score=4, wickets=0, legal_balls=1, commentary=[]))
    assert ev[0].innings == 2 and ev[0].runs == 4
