"""
Feature engineering for ball-by-ball outcome prediction.

Core design principle: NO LEAKAGE.
Every feature for a given ball must only use information that was already
known *before* that ball was bowled (career stats computed from balls
strictly earlier in time, current match situation up to that point, etc.).
We sort by (match_id, inning, over, ball) and build running/expanding
statistics as we go.

Feature groups produced:
  1. Batsman career form   (career SR, avg, boundary%, dismissal rate ... up to this point)
  2. Bowler career form    (career economy, wickets/ball, dot%, ... up to this point)
  3. Head-to-head           (this batsman vs this bowler, historical, if seen before)
  4. Match situation        (over, ball, phase, wickets down, current run rate,
                             balls remaining, score)
  5. Categorical context     (venue, batting_team, bowling_team) -- left as
                             categorical dtype for HistGradientBoostingClassifier

Target: outcome class in {0,1,2,3,4,6,W} built from runs_batsman + is_wicket.
"""

import numpy as np
import pandas as pd

OUTCOME_CLASSES = ["0", "1", "2", "3", "4", "6", "W"]

CATEGORICAL_COLS = ["batsman", "bowler", "venue", "batting_team", "bowling_team", "phase"]

NUMERIC_FEATURE_COLS = [
    "over", "ball", "wickets_down_before", "score_before",
    "balls_remaining", "current_run_rate",
    "bat_career_balls", "bat_career_sr", "bat_career_avg_runs_per_dismissal",
    "bat_career_boundary_pct", "bat_career_dot_pct",
    "bowl_career_balls", "bowl_career_economy", "bowl_career_wicket_rate",
    "bowl_career_dot_pct",
    "h2h_balls", "h2h_runs_per_ball", "h2h_dismissals",
]

ALL_FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_FEATURE_COLS


def _phase(over):
    if over < 6:
        return "powerplay"
    if over >= 16:
        return "death"
    return "middle"


def _outcome_class(row):
    if row["is_wicket"] == 1:
        return "W"
    r = row["runs_batsman"]
    return str(int(r)) if r in (0, 1, 2, 3, 4, 6) else "0"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    df must have columns:
      match_id, inning, batting_team, bowling_team, venue, over, ball,
      batsman, bowler, runs_batsman, runs_extras, runs_total, is_wicket,
      wickets_down_before, score_before
    Returns a new dataframe with engineered features + 'outcome' target,
    sorted chronologically, safe from leakage.
    """
    df = df.copy()
    df = df.sort_values(["match_id", "inning", "over", "ball"]).reset_index(drop=True)

    df["phase"] = df["over"].apply(_phase)
    df["balls_remaining"] = (20 - df["over"]) * 6 - (df["ball"] - 1)
    df["balls_remaining"] = df["balls_remaining"].clip(lower=0)
    balls_bowled_in_innings = df["over"] * 6 + (df["ball"] - 1)
    df["current_run_rate"] = np.where(
        balls_bowled_in_innings > 0,
        df["score_before"] / (balls_bowled_in_innings / 6.0),
        0.0,
    )

    df["outcome"] = df.apply(_outcome_class, axis=1)

    # running per-player and per-matchup accumulators (expanding, pre-ball values)
    bat_runs, bat_balls, bat_dismissals, bat_boundaries, bat_dots = {}, {}, {}, {}, {}
    bowl_runs, bowl_balls, bowl_wkts, bowl_dots = {}, {}, {}, {}
    h2h_runs, h2h_balls, h2h_dismissals = {}, {}, {}

    def g(d, k, default=0):
        return d.get(k, default)

    out_bat_balls, out_bat_sr, out_bat_avg, out_bat_bpct, out_bat_dpct = [], [], [], [], []
    out_bowl_balls, out_bowl_econ, out_bowl_wr, out_bowl_dpct = [], [], [], []
    out_h2h_balls, out_h2h_rpb, out_h2h_dis = [], [], []

    for row in df.itertuples(index=False):
        bat, bowl = row.batsman, row.bowler
        key = (bat, bowl)

        bb = g(bat_balls, bat)
        out_bat_balls.append(bb)
        out_bat_sr.append((g(bat_runs, bat) / bb * 100) if bb > 0 else 0.0)
        dismissals = g(bat_dismissals, bat)
        out_bat_avg.append((g(bat_runs, bat) / dismissals) if dismissals > 0 else g(bat_runs, bat))
        out_bat_bpct.append((g(bat_boundaries, bat) / bb) if bb > 0 else 0.0)
        out_bat_dpct.append((g(bat_dots, bat) / bb) if bb > 0 else 0.0)

        bwb = g(bowl_balls, bowl)
        out_bowl_balls.append(bwb)
        out_bowl_econ.append((g(bowl_runs, bowl) / bwb * 6) if bwb > 0 else 0.0)
        out_bowl_wr.append((g(bowl_wkts, bowl) / bwb) if bwb > 0 else 0.0)
        out_bowl_dpct.append((g(bowl_dots, bowl) / bwb) if bwb > 0 else 0.0)

        h2b = g(h2h_balls, key)
        out_h2h_balls.append(h2b)
        out_h2h_rpb.append((g(h2h_runs, key) / h2b) if h2b > 0 else 0.0)
        out_h2h_dis.append(g(h2h_dismissals, key))

        # update accumulators AFTER recording pre-ball state
        runs_b = row.runs_batsman
        is_wkt = row.is_wicket
        bat_runs[bat] = g(bat_runs, bat) + runs_b
        bat_balls[bat] = bb + 1
        if runs_b == 0:
            bat_dots[bat] = g(bat_dots, bat) + 1
        if runs_b in (4, 6):
            bat_boundaries[bat] = g(bat_boundaries, bat) + 1
        if is_wkt:
            bat_dismissals[bat] = dismissals + 1

        bowl_runs[bowl] = g(bowl_runs, bowl) + row.runs_total
        bowl_balls[bowl] = bwb + 1
        if row.runs_total == 0:
            bowl_dots[bowl] = g(bowl_dots, bowl) + 1
        if is_wkt:
            bowl_wkts[bowl] = g(bowl_wkts, bowl) + 1

        h2h_runs[key] = g(h2h_runs, key) + runs_b
        h2h_balls[key] = h2b + 1
        if is_wkt:
            h2h_dismissals[key] = g(h2h_dismissals, key) + 1

    df["bat_career_balls"] = out_bat_balls
    df["bat_career_sr"] = out_bat_sr
    df["bat_career_avg_runs_per_dismissal"] = out_bat_avg
    df["bat_career_boundary_pct"] = out_bat_bpct
    df["bat_career_dot_pct"] = out_bat_dpct

    df["bowl_career_balls"] = out_bowl_balls
    df["bowl_career_economy"] = out_bowl_econ
    df["bowl_career_wicket_rate"] = out_bowl_wr
    df["bowl_career_dot_pct"] = out_bowl_dpct

    df["h2h_balls"] = out_h2h_balls
    df["h2h_runs_per_ball"] = out_h2h_rpb
    df["h2h_dismissals"] = out_h2h_dis

    for c in CATEGORICAL_COLS:
        df[c] = df[c].astype("category")

    return df


def compute_player_state(history_df: pd.DataFrame):
    """
    Given the FULL historical ball-by-ball dataframe (already featured or raw),
    compute current career stats for every batsman/bowler and every h2h pair.
    Used at prediction time to build a feature row for a hypothetical next ball.
    Returns a dict of lookup dicts.
    """
    raw = history_df.copy()
    if "outcome" not in raw.columns:
        raw = build_features(raw)

    state = {"bat": {}, "bowl": {}, "h2h": {}}

    for bat, g_ in raw.groupby("batsman", observed=True):
        balls = len(g_)
        runs = g_["runs_batsman"].sum()
        dismissals = g_["is_wicket"].sum()
        boundaries = g_["runs_batsman"].isin([4, 6]).sum()
        dots = (g_["runs_batsman"] == 0).sum()
        state["bat"][bat] = {
            "bat_career_balls": balls,
            "bat_career_sr": (runs / balls * 100) if balls else 0.0,
            "bat_career_avg_runs_per_dismissal": (runs / dismissals) if dismissals else runs,
            "bat_career_boundary_pct": (boundaries / balls) if balls else 0.0,
            "bat_career_dot_pct": (dots / balls) if balls else 0.0,
        }

    for bowl, g_ in raw.groupby("bowler", observed=True):
        balls = len(g_)
        runs = g_["runs_total"].sum()
        wkts = g_["is_wicket"].sum()
        dots = (g_["runs_total"] == 0).sum()
        state["bowl"][bowl] = {
            "bowl_career_balls": balls,
            "bowl_career_economy": (runs / balls * 6) if balls else 0.0,
            "bowl_career_wicket_rate": (wkts / balls) if balls else 0.0,
            "bowl_career_dot_pct": (dots / balls) if balls else 0.0,
        }

    for (bat, bowl), g_ in raw.groupby(["batsman", "bowler"], observed=True):
        balls = len(g_)
        runs = g_["runs_batsman"].sum()
        dis = g_["is_wicket"].sum()
        state["h2h"][(bat, bowl)] = {
            "h2h_balls": balls,
            "h2h_runs_per_ball": (runs / balls) if balls else 0.0,
            "h2h_dismissals": dis,
        }

    return state
