"""Train the win-probability model on all men's T20 cricket in data/cricsheet/.

Protocol (same discipline as the CSE558 project):
  * whole matches stay on one side of every split
  * model choice picked on calendar-year 2023 (validation), fitting on 2008-2022
  * final model refit on 2008-2023, reported once on 2024-2026
  * excluded: no-results, ties, D/L and reduced-overs games, super overs
  * only states where the match is still undecided are used

Run-based features are relative to a `par` that uses only earlier data:
  global_par(y)  = mean 1st-innings total of all T20s in years y-2..y-1 (shrunk to a prior)
  comp_par(c,y)  = same for competition c, shrunk toward global_par
  venue_adj      = how much a ground has scored above/below its competition's par in
                   *earlier* matches (shrunk toward 0)
  par            = comp_par * (1 + venue_adj)

Usage:  python -m app.train --data data/ --out models/
        (reads data/cricsheet/*_json.zip, or a folder of zips you point --data at)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.cricsheet import load_cricsheet
from app.features import FEATURES_INN1, FEATURES_INN2, build_features
from app.teams import canon

PRIOR_PAR = 150.0      # where a brand-new T20 world starts
K_GLOBAL = 50          # matches of "prior" weight for the global par
K_COMP = 20            # matches of weight pulling a competition toward the global par
K_VENUE = 8            # matches of weight pulling a ground toward its competition's par
VENUE_CLIP = 0.25
ELO_K = 10             # rating points moved per match (6-25 all scored the same on the 2023 validation year)
ELO_REGRESS = 0.3      # each new calendar year, pull every team 30% of the way back to 1500
FIRST_YEAR = 2008


def _prev_two(table: dict, key_fn, y: int):
    s = n = 0
    for yy in (y - 2, y - 1):
        a = table.get(key_fn(yy))
        if a:
            s += a[0]
            n += a[1]
    return s, n


def add_par(m: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Add global_par, comp_par, venue_adj, par to the (date-sorted) match table.
    Returns (matches, live tables used by the app for matches in progress)."""
    g = {int(y): (float(r["sum"]), int(r["count"])) for y, r in m.groupby("year").first_innings_runs.agg(["sum", "count"]).iterrows()}
    c = {(k, int(y)): (float(r["sum"]), int(r["count"]))
         for (k, y), r in m.groupby(["comp", "year"]).first_innings_runs.agg(["sum", "count"]).iterrows()}

    def gpar(y: int) -> float:
        s, n = _prev_two(g, lambda yy: yy, y)
        return (s + K_GLOBAL * PRIOR_PAR) / (n + K_GLOBAL)

    def cpar(comp: str, y: int) -> float:
        s, n = _prev_two(c, lambda yy: (comp, yy), y)
        return (s + K_COMP * gpar(y)) / (n + K_COMP)

    m = m.copy()
    m["global_par"] = [gpar(y) for y in m.year]
    m["comp_par"] = [cpar(k, y) for k, y in zip(m.comp, m.year)]
    # venue adjustment: expanding, strictly from earlier matches
    acc: dict[str, list] = {}
    adj = []
    for v, first, cp in zip(m.venue, m.first_innings_runs, m.comp_par):
        s, n = acc.get(v, (0.0, 0))
        adj.append(float(np.clip(s / (n + K_VENUE), -VENUE_CLIP, VENUE_CLIP)))
        acc[v] = (s + first / cp - 1.0, n + 1)
    m["venue_adj"] = adj
    m["par"] = m.comp_par * (1 + m.venue_adj)
    # tables for live use: current par per competition, and each ground's adjustment today
    ly = int(m.year.max())
    live = {
        "as_of_year": ly,
        "global_par": round(float((lambda s, n: (s + K_GLOBAL * PRIOR_PAR) / (n + K_GLOBAL))(*_prev_two(g, lambda yy: yy, ly + 1))), 1),
        "comp_par": {k: round(float(cpar(k, ly + 1)), 1) for k in sorted(m.comp.unique())},
        "venue_adj": {v: round(float(np.clip(s / (n + K_VENUE), -VENUE_CLIP, VENUE_CLIP)), 4)
                      for v, (s, n) in acc.items() if n >= 3},
    }
    return m, live


def add_elo(m: pd.DataFrame, k: float = ELO_K, regress: float = ELO_REGRESS) -> tuple[pd.DataFrame, dict]:
    """Team strength as an Elo rating, computed strictly from earlier matches: elo_t1 / elo_t2 are the ratings of
    team1 / team2 *before* the match, so a match's own result never leaks into its own features.
    Renamed franchises share one rating (app/teams.py). Returns (matches with elo_t1, elo_t2, live tables)."""
    order = m.sort_values(["date", "match_id"])
    r: dict[str, float] = {}
    last_year: dict[str, int] = {}
    pre: dict = {}
    for mid, a, b, w, y in zip(order.match_id, order.team1.map(canon), order.team2.map(canon),
                               order.winner.map(canon), order.year):
        for x in (a, b):
            if last_year.get(x, y) < y:                     # first match of a new season: regress toward 1500
                r[x] = 1500 + (r[x] - 1500) * (1 - regress)
            last_year[x] = y
        ra, rb = r.get(a, 1500.0), r.get(b, 1500.0)
        pre[mid] = (ra, rb)
        if w in (a, b):
            ea = 1 / (1 + 10 ** (-(ra - rb) / 400))
            sa = 1.0 if w == a else 0.0
            r[a], r[b] = ra + k * (sa - ea), rb - k * (sa - ea)
    m = m.copy()
    m["elo_t1"] = m.match_id.map(lambda i: pre[i][0])
    m["elo_t2"] = m.match_id.map(lambda i: pre[i][1])
    live = {"elo": {t: round(v, 1) for t, v in sorted(r.items())}, "elo_year": dict(sorted(last_year.items())),
            "elo_params": {"k": k, "regress": regress}}
    return m, live


def load(data_dir: Path):
    root = data_dir / "cricsheet" if (data_dir / "cricsheet").exists() else data_dir
    m, b, audit = load_cricsheet(root)
    m = m[m.year >= FIRST_YEAR].reset_index(drop=True)
    m, live = add_par(m)
    m, elo_live = add_elo(m)
    live.update(elo_live)
    m["is_intl"] = (m.comp == "intl").astype(int)
    m["impact_era"] = ((m.comp == "ipl") & (m.year >= 2023)).astype(int)
    keep = ["match_id", "comp", "year", "winner", "par", "venue_adj", "is_intl", "impact_era", "team1", "elo_t1", "elo_t2"]
    d = b.merge(m[keep], on="match_id")
    d["y"] = (d.batting_team == d.winner).astype(int)
    # rating gap from the batting side's point of view, in units of 400 points
    d["elo_diff"] = np.where(d.batting_team == d.team1, d.elo_t1 - d.elo_t2, d.elo_t2 - d.elo_t1) / 400.0
    return m, d, live, audit


def undecided(b: pd.DataFrame) -> pd.DataFrame:
    """Keep only states that are real predictions."""
    keep = (b.balls < 120) & (b.wickets < 10)
    keep &= ~((b.innings == 2) & (b.runs >= b.target))
    return b[keep]


def make_model(kind: str):
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, max_iter=300,
                                          early_stopping=True, validation_fraction=0.1, random_state=0)


def weights(years: pd.Series, half_life: float | None, latest: int) -> np.ndarray | None:
    if half_life is None:
        return None
    return 0.5 ** ((latest - years.to_numpy()) / half_life)


def fit(kind, X, y, w):
    mdl = make_model(kind)
    if kind == "logreg":
        mdl.fit(X, y, logisticregression__sample_weight=w)
    else:
        mdl.fit(X, y, sample_weight=w)
    return mdl


def metrics(y, p) -> dict:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return {"n": int(len(y)), "accuracy": round(float(accuracy_score(y, p > 0.5)), 4),
            "log_loss": round(float(log_loss(y, p)), 4), "brier": round(float(brier_score_loss(y, p)), 4)}


def run(data_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    matches, balls, live, audit = load(data_dir)
    b = undecided(balls)
    report: dict = {"matches_by_comp": matches.groupby("comp").size().to_dict(), "matches": int(len(matches)),
                    "rows": int(len(b)), "source_audit": audit, "innings": {}}
    models = {}
    for inn, cols in ((1, FEATURES_INN1), (2, FEATURES_INN2)):
        d = b[b.innings == inn]
        train, val, test = d[d.year <= 2022], d[d.year == 2023], d[d.year >= 2024]
        Xtr, Xva = build_features(train, inn), build_features(val, inn)
        trials = []
        for kind in ("logreg", "hgb"):
            for hl in (None, 4.0):
                mdl = fit(kind, Xtr, train.y, weights(train.year, hl, 2022))
                pv = mdl.predict_proba(Xva)[:, 1]
                trials.append({"kind": kind, "half_life": hl, **metrics(val.y, pv)})
        best = min(trials, key=lambda t: t["log_loss"])
        trval = pd.concat([train, val])
        final = fit(best["kind"], build_features(trval, inn), trval.y, weights(trval.year, best["half_life"], 2023))
        pt = final.predict_proba(build_features(test, inn))[:, 1]
        base = float(trval.y.mean())
        yt = test.y.to_numpy()
        phases = {}
        for name, lo, hi in (("overs 1-6", 0, 36), ("overs 7-15", 36, 90), ("overs 16-20", 90, 120)):
            s = ((test.balls >= lo) & (test.balls < hi)).to_numpy()
            phases[name] = metrics(yt[s], pt[s])
        by_comp = {}
        for comp, idx in test.groupby("comp").indices.items():
            if len(idx) < 500:
                continue
            by_comp[comp] = {**metrics(yt[idx], pt[idx]), "matches": int(test.match_id.iloc[idx].nunique()),
                             "mean_predicted": round(float(pt[idx].mean()), 3), "mean_observed": round(float(yt[idx].mean()), 3)}
        bins = np.linspace(0, 1, 11)
        bi = np.clip(np.digitize(pt, bins) - 1, 0, 9)
        calib = [{"bucket": f"{bins[i]:.1f}-{bins[i+1]:.1f}", "n": int((bi == i).sum()),
                  "predicted": round(float(pt[bi == i].mean()), 3), "observed": round(float(yt[bi == i].mean()), 3)}
                 for i in range(10) if (bi == i).sum() > 50]
        report["innings"][str(inn)] = {
            "validation_2023_trials": trials, "chosen": {k: best[k] for k in ("kind", "half_life")},
            "test_2024_2026": metrics(yt, pt),
            "test_mean_predicted": round(float(pt.mean()), 4), "test_mean_observed": round(float(yt.mean()), 4),
            "test_baseline_log_loss_always_prior": round(float(log_loss(yt, np.full(len(yt), base))), 4),
            "test_by_phase": phases, "test_by_competition": by_comp, "calibration": calib,
        }
        models[inn] = {"model": final, "features": cols}
    (out_dir / "meta.json").write_text(json.dumps(live))
    # per-match context for the replay page: which zip the match is in, and the par it was predicted against
    matches[["match_id", "src", "comp", "date", "year", "venue", "city", "team1", "team2", "winner",
             "first_innings_runs", "par", "venue_adj", "is_intl", "impact_era", "elo_t1", "elo_t2"]].round(4).to_csv(out_dir / "matches.csv", index=False)
    joblib.dump(models, out_dir / "winprob.joblib")
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("models"))
    a = ap.parse_args()
    print(json.dumps(run(a.data, a.out), indent=1))
