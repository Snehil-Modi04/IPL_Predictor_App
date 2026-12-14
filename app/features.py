"""Match-state features, shared by training and live inference.

State is always "after the last legal ball": runs, wickets, legal balls bowled
(and, in the 2nd innings, the target). One feature function serves both the
pandas training frame and a single live state, so they cannot drift apart.

Every run-based quantity is expressed relative to `par`: the typical first-innings
total of this competition (and ground) over the previous two calendar years. Scoring
differs between competitions and drifts over time (IPL jumped in the Impact Player
era), and absolute targets were miscalibrated; relative-to-par features carry across.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MAX_BALLS = 120
DEFAULT_PAR = 175.0

FEATURES_INN1 = ["runs_rel", "wickets", "balls_left", "crr_rel", "proj_rel", "resources",
                 "proj_x_res", "impact_era", "venue_adj", "is_intl", "elo_diff", "elo_x_res"]
FEATURES_INN2 = ["need_rel", "balls_left", "wickets", "rrr_rel", "crr_rel", "rrr_minus_crr_rel",
                 "resources", "need_per_resource_rel", "target_rel", "impact_era", "venue_adj", "is_intl",
                 "elo_diff", "elo_x_res"]


def build_features(df: pd.DataFrame, innings: int) -> pd.DataFrame:
    """df needs: runs, wickets, balls (legal balls bowled), impact_era, par;
    and for innings 2 also: target."""
    runs = df["runs"].astype(float)
    wk = df["wickets"].astype(float)
    balls = df["balls"].astype(float)
    par = df["par"].astype(float)
    par_rpb = par / MAX_BALLS                       # par runs per ball
    left = (MAX_BALLS - balls).clip(lower=0)
    resources = (10 - wk) / 10 * left / MAX_BALLS    # wickets in hand x balls left, 0..1
    crr_rpb = runs / balls.clip(lower=1)             # runs per ball so far (0 at ball 0)
    out = pd.DataFrame(index=df.index)
    out["balls_left"] = left
    out["wickets"] = wk
    out["crr_rel"] = crr_rpb / par_rpb
    out["resources"] = resources
    out["impact_era"] = df["impact_era"].astype(float)
    # venue_adj: how much higher/lower this ground scores than its competition's par (already
    # folded into `par`; kept as its own feature so the model can see how strong the adjustment was)
    out["venue_adj"] = df["venue_adj"].astype(float) if "venue_adj" in df else 0.0
    out["is_intl"] = df["is_intl"].astype(float) if "is_intl" in df else 0.0
    # team strength: (batting side's Elo - bowling side's Elo) / 400, from matches before this one (0 = unknown / equal).
    # Strength matters most while many resources are left, hence the interaction.
    out["elo_diff"] = df["elo_diff"].astype(float) if "elo_diff" in df else 0.0
    out["elo_x_res"] = out["elo_diff"] * resources
    if innings == 1:
        w = balls / (balls + 30.0)                   # trust the innings' own rate more as it ages
        rate = w * crr_rpb + (1 - w) * par_rpb
        proj = runs + left * rate * (1 - 0.35 * wk / 10)
        out["runs_rel"] = runs / par
        out["proj_rel"] = proj / par
        out["proj_x_res"] = out["proj_rel"] * resources
        return out[FEATURES_INN1]
    target = df["target"].astype(float)
    need = (target - runs).clip(lower=0)
    rrr_rpb = np.where(left > 0, need / left.clip(lower=1), 6.0)
    rrr_rpb = np.clip(rrr_rpb, 0, 6.0)
    out["need_rel"] = need / par
    out["rrr_rel"] = rrr_rpb / par_rpb
    out["rrr_minus_crr_rel"] = out["rrr_rel"] - out["crr_rel"]
    out["need_per_resource_rel"] = np.clip(need / par / (resources + 0.02), 0, 20)
    out["target_rel"] = target / par
    return out[FEATURES_INN2]


def single_state(innings: int, runs: int, wickets: int, balls: int,
                 target: int | None = None, impact_era: int = 1, par: float = DEFAULT_PAR,
                 venue_adj: float = 0.0, is_intl: int = 0, elo_diff: float = 0.0) -> pd.DataFrame:
    row = {"runs": runs, "wickets": wickets, "balls": balls, "impact_era": impact_era, "par": par,
           "venue_adj": venue_adj, "is_intl": is_intl, "elo_diff": elo_diff}
    if innings == 2:
        if target is None:
            raise ValueError("innings 2 needs a target")
        row["target"] = target
    return build_features(pd.DataFrame([row]), innings)
