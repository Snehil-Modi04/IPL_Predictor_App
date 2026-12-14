"""Inference wrapper around the trained win-probability models."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import joblib

from app.teams import canon
from app.features import MAX_BALLS, single_state

# 1st-innings predictions were over-confident on 2024-26 (see models/metrics.json):
# the model's 90%+ calls came true ~91% of the time and its <10% calls ~1%. We cap them and flag them.
INN1_CAP = (0.10, 0.90)

# Cricbuzz series names -> competition code used in training
SERIES_RULES = [
    (r"indian premier league", "ipl"), (r"big bash", "bbl"), (r"pakistan super league", "psl"),
    (r"caribbean premier league", "cpl"), (r"\bsa20\b", "sa20"), (r"bangladesh premier league", "bpl"),
    (r"international league t20|\bilt20\b", "ilt20"), (r"major league cricket", "mlc"),
    (r"lanka premier league", "lpl"), (r"vitality blast|t20 blast", "blast"),
]


def detect_competition(series_name: str | None, match_type: str | None = None) -> str | None:
    """Best-effort competition code from Cricbuzz header fields; None if we don't know it."""
    name = (series_name or "").lower()
    if "women" in name:
        return None                       # the model is trained on men's T20 only
    for pat, code in SERIES_RULES:
        if re.search(pat, name):
            return code
    if (match_type or "").lower() == "international" or " tour of " in name or "t20 world cup" in name:
        return "intl"
    return None


@dataclass
class Prediction:
    p_bat: float           # probability the BATTING side wins
    reliability: str       # "ok" | "low" (1st innings / unknown competition) | "final" (result decided)


class Predictor:
    def __init__(self, models_dir: str | Path = "models"):
        d = Path(models_dir)
        self.models = joblib.load(d / "winprob.joblib")
        meta = json.loads((d / "meta.json").read_text())
        self.as_of_year = int(meta["as_of_year"])
        self.global_par = float(meta["global_par"])
        self.comp_par: dict[str, float] = meta["comp_par"]
        self.venue_adj: dict[str, float] = meta["venue_adj"]
        self.elo: dict[str, float] = meta.get("elo", {})                 # team strength as of the end of the training data
        self.elo_year: dict[str, int] = meta.get("elo_year", {})
        self.elo_regress: float = float(meta.get("elo_params", {}).get("regress", 0.0))
        self._by_base = {}
        for k, v in self.venue_adj.items():
            self._by_base.setdefault(k.split(",")[0].strip(), v)
        # kept for /api/health
        self.par = self.global_par
        self.par_seasons = [self.as_of_year - 1, self.as_of_year]

    # Cricbuzz and Cricsheet name some grounds differently. Renames that matching by words cannot catch:
    _VENUE_ALIASES = {"the gabba": "brisbane cricket ground", "gabba": "brisbane cricket ground",
                      "optus stadium": "perth stadium"}
    _GENERIC = {"the", "stadium", "cricket", "ground", "grounds", "international", "oval", "park", "club", "sports",
                "complex", "academy", "field", "of", "and", "no", "arena", "gardens"}

    @staticmethod
    def _norm(name: str) -> str:            # same normalisation as the stored venue keys
        return re.sub(r"\s+", " ", name.strip().lower())

    def _words(self, name: str) -> frozenset:
        text = re.sub(r"[^\w ]+", " ", name.lower())
        return frozenset(w for w in text.split() if w not in self._GENERIC)

    def venue_match(self, name: str | None) -> tuple[str | None, float]:
        """(matched venue key or None, adjustment). Tries, in order: the exact name, the part before the
        comma, a known alias, then the distinctive words ("Zayed Cricket Stadium" -> "Sheikh Zayed Stadium").
        An ambiguous word match returns nothing: no adjustment is better than the wrong ground's."""
        if not name:
            return None, 0.0
        k = self._norm(name)
        if k in self.venue_adj:
            return k, self.venue_adj[k]
        base = k.split(",")[0].strip()
        if base in self._by_base:
            return base, self._by_base[base]
        alias = self._VENUE_ALIASES.get(base)
        if alias:
            for cand in (alias, *[c for c in self.venue_adj if c.split(",")[0].strip() == alias]):
                if cand in self.venue_adj:
                    return cand, self.venue_adj[cand]
        q = self._words(base)
        if not q:
            return None, 0.0
        best, best_extra = [], None
        for cand in self.venue_adj:
            w = self._words(cand.split(",")[0])
            if not w or not (q <= w or w <= q):
                continue
            extra = len(w ^ q)
            if best_extra is None or extra < best_extra:
                best, best_extra = [cand], extra
            elif extra == best_extra:
                best.append(cand)
        bases = {c.split(",")[0].strip() for c in best}
        if len(bases) == 1:
            return best[0], self.venue_adj[best[0]]
        return None, 0.0

    def venue_lookup(self, name: str | None) -> float:
        return self.venue_match(name)[1]

    def team_elo(self, name: str | None, year: int) -> float | None:
        """A team's rating going into a match in `year` (None if the team is not in the training data).
        Applies the same new-season pull toward 1500 that training applies."""
        k = canon(name)
        if k is None or k not in self.elo:
            return None
        r = self.elo[k]
        if self.elo_year.get(k, year) < year:
            r = 1500 + (r - 1500) * (1 - self.elo_regress)
        return r

    def context(self, comp: str | None, venue: str | None = None, year: int | None = None,
                team1: str | None = None, team2: str | None = None) -> dict:
        """Everything the features need about *where* the match is played. Unknown competition
        falls back to the all-T20 par and marks predictions 'low'."""
        known = comp in self.comp_par
        vadj = self.venue_lookup(venue)
        par = (self.comp_par[comp] if known else self.global_par) * (1 + vadj)
        year = year or self.as_of_year
        e1, e2 = self.team_elo(team1, year), self.team_elo(team2, year)
        return {"comp": comp if known else None, "par": round(par, 2), "venue_adj": round(vadj, 4),
                "is_intl": int(comp == "intl"), "impact_era": int(comp == "ipl" and year >= 2023),
                "known": known,
                # team strength; an unknown side counts as average, and elo_known says whether both were found
                "elo_team1": round(e1 if e1 is not None else 1500.0, 1), "elo_team2": round(e2 if e2 is not None else 1500.0, 1),
                "elo_known": e1 is not None and e2 is not None}

    def predict(self, innings: int, runs: int, wickets: int, balls: int,
                target: int | None = None, ctx: dict | None = None, bat_is_team1: bool | None = None) -> Prediction:
        ctx = ctx or self.context(None)
        if innings == 2:
            if target is None:
                raise ValueError("innings 2 needs a target")
            if runs >= target:
                return Prediction(1.0, "final")
            if wickets >= 10 or balls >= MAX_BALLS:
                return Prediction(0.5 if runs == target - 1 else 0.0, "final")
        elif innings == 1 and balls == 0:
            return Prediction(0.5, "low")
        if innings not in (1, 2):
            raise ValueError("only innings 1 and 2 are modelled")
        elo_diff = 0.0
        if bat_is_team1 is not None:
            gap = (ctx.get("elo_team1", 1500.0) - ctx.get("elo_team2", 1500.0)) / 400.0
            elo_diff = gap if bat_is_team1 else -gap
        X = single_state(innings, runs, wickets, min(balls, MAX_BALLS), target, ctx["impact_era"], ctx["par"],
                         ctx["venue_adj"], ctx["is_intl"], elo_diff)
        p = float(self.models[innings]["model"].predict_proba(X)[0, 1])
        if innings == 1:
            return Prediction(min(max(p, INN1_CAP[0]), INN1_CAP[1]), "low")
        return Prediction(min(max(p, 0.001), 0.999), "ok" if ctx.get("known", True) else "low")
