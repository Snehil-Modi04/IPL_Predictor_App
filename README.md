# T20 win-probability web app

Ball-by-ball win probability for T20 matches. One FastAPI app serves the API, a Server-Sent-Events
stream and the static frontend (`web/`).

```
Cricbuzz ─poll 12 s─► poller ─► BallTracker ─► win-prob model ─► MatchBoard ─SSE─► browsers
                       (app/poller.py) (app/scraper.py) (app/model.py)  (app/board.py)
Cricsheet zips ─► replay (app/replay.py) ─────────────────────────────────┘   (same pipeline)
```

## Run locally

```bash
pip install -r requirements-dev.txt
# put the Cricsheet JSON zips in data/cricsheet/ (see data/README.txt)
python -m app.train --data data --out models      # ~35 s; writes models/winprob.joblib, matches.csv, metrics.json, meta.json
uvicorn app.main:app --port 8000                  # open http://localhost:8000, pick a competition + match, press "Replay"
pytest                                            # 34 tests (data-dependent ones skip if the zips are missing)
```

Replay controls: pause / play, previous and next ball, and a full-width slider to jump to any ball. On a live match the same controls let you look back and jump to live.

Live tracking is on by default: the server finds live T20 matches on Cricbuzz every 5 min and lists them under "Live now" (`LIVE_DISCOVERY=0` turns it off),
or track one manually: `curl -X POST "localhost:8000/api/track?url=https://www.cricbuzz.com/live-cricket-scores/<id>/<slug>"`.

## Deploy (one small always-on server)

```bash
cp .env.example .env   # DOMAIN=yourdomain.example  ADMIN_TOKEN=some-long-random-string
docker compose up -d --build
```

Needs a server that stays on during matches (not serverless; free tiers that spin down will stop the poller).
Keep `--workers 1`. Check `/api/health`: `seconds_since_last_ball` should stay under ~60 during live play.

## What the model is (and is not)

* Trained on men's T20 from 11 competitions (T20 internationals, IPL, BBL, PSL, CPL, SA20, BPL, ILT20, MLC, LPL,
  T20 Blast; 8,172 usable matches, 2008–2026). Rain-reduced, D/L, tied and no-result matches are excluded.
* Logistic regression / gradient boosting chosen on 2023, tested once on 2024–26 (`models/metrics.json`, which also
  reports every competition separately).
* Match state (score, wickets, balls, target) plus **team strength**: an Elo rating per team, computed only from matches
  played before each game (renamed franchises share one rating; `app/teams.py`). No individual players yet. Run totals are
  measured against a **par** for that competition (last two calendar years, shrunk toward the all-T20 average)
  adjusted for the ground's past scoring.
* 2nd innings: ~84% accurate and calibrated overall on 2024–26 (log loss 0.346). 1st innings: ~69% (log loss 0.574; it was
  ~67% / 0.592 before team strength) and still over-confident at the extremes, so the app caps it at 10–90% and says so on screen.
  Team strength helps most in the first six overs (61% -> 65%) and not at all in the last five overs of a chase.
* Ratings are only comparable between teams of a similar level: weak teams that mostly play each other can look strong.
* Per-competition fit varies (small leagues like MLC and LPL are clearly worse; see `test_by_competition`).
* A live match from a competition outside this list (women's, domestic, other leagues) is still predicted, using the
  all-T20 average, and is flagged on screen as less reliable.

## Known limits

* Live path is tested on a saved finished-match page and mocked HTTP, **not yet on a live match** — do a dry run on the next live T20.
* If Cricbuzz changes its page, `parse_page` raises and the poller backs off and flags "data source problem"; fix `app/scraper.py` and re-save a fixture.
* Scraping is for personal/academic use. Don't republish the data commercially; use a licensed feed for that.
