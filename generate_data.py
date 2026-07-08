"""
Generates a realistic synthetic ball-by-ball T20 cricket dataset.

Why synthetic data? So this whole project runs end-to-end with zero setup.
Every batsman/bowler has a hidden "skill" profile that genuinely drives
outcomes (aggression, control, pace-vs-spin, death-overs skill, etc.), so the
model has real signal to learn from -- not random noise.

TO USE YOUR OWN REAL DATA INSTEAD:
Replace the output of this script with a CSV that has (at minimum) these
columns, one row per ball:

    match_id, inning, batting_team, bowling_team, venue, over, ball,
    batsman, non_striker, bowler, runs_batsman, runs_extras, runs_total,
    is_wicket, dismissal_kind, player_out

This is exactly the schema used by most public ball-by-ball IPL/T20 datasets
(e.g. Kaggle "IPL Ball-by-Ball", or cricsheet.org data converted to CSV).
As long as your CSV has these columns, everything downstream (feature
engineering, training, prediction) works unchanged.
"""

from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

TEAMS = ["Mumbai Titans", "Chennai Kings", "Delhi Capitals", "Punjab Kings",
          "Kolkata Riders", "Bangalore Strikers", "Rajasthan Royals", "Hyderabad Sun"]

VENUES = ["Wankhede Stadium", "Eden Gardens", "Chinnaswamy Stadium",
          "Chepauk Stadium", "Arun Jaitley Stadium", "Narendra Modi Stadium"]

N_BATSMEN = 60
N_BOWLERS = 50

def make_players():
    """Give every player a hidden skill vector that actually drives outcomes."""
    batsmen = {}
    for i in range(N_BATSMEN):
        name = f"Batsman_{i:02d}"
        batsmen[name] = {
            "aggression": RNG.beta(2, 2),       # tendency to go for boundaries
            "control": RNG.beta(3, 2),          # ability to avoid dismissal
            "vs_pace": RNG.beta(2.5, 2),
            "vs_spin": RNG.beta(2.5, 2),
            "death_overs_skill": RNG.beta(2, 2),
        }
    bowlers = {}
    bowl_types = ["pace", "spin"]
    for i in range(N_BOWLERS):
        name = f"Bowler_{i:02d}"
        bowlers[name] = {
            "type": RNG.choice(bowl_types),
            "economy_skill": RNG.beta(3, 2),    # higher = more economical
            "wicket_skill": RNG.beta(2, 3),      # higher = more wicket-taking
            "death_overs_skill": RNG.beta(2, 2),
        }
    return batsmen, bowlers

BATSMEN, BOWLERS = make_players()
BATSMEN_LIST = list(BATSMEN.keys())
BOWLERS_LIST = list(BOWLERS.keys())

OUTCOME_VALUES = np.array([0, 1, 2, 3, 4, 6])

def simulate_ball(bat, bowl, over, wickets_down, phase):
    """Return (runs_batsman, is_wicket, extras) for one ball based on skills."""
    b = BATSMEN[bat]
    w = BOWLERS[bowl]

    matchup_skill = b["vs_pace"] if w["type"] == "pace" else b["vs_spin"]

    # phase multipliers: powerplay (overs 0-5) and death (overs 16-19) -> more runs
    phase_boost = {"powerplay": 1.25, "middle": 0.9, "death": 1.5}[phase]
    death_factor = b["death_overs_skill"] if phase == "death" else 1.0
    bowler_death_control = w["death_overs_skill"] if phase == "death" else 1.0

    # pressure increases as wickets fall
    pressure = 1.0 - 0.05 * wickets_down

    aggression_score = (b["aggression"] * matchup_skill * phase_boost
                         * death_factor * pressure) / max(w["economy_skill"], 0.15)

    # wicket probability: higher bowler wicket_skill & lower batsman control -> more likely
    base_wicket_prob = 0.045 * (w["wicket_skill"] / max(b["control"], 0.15))
    base_wicket_prob *= (1.15 if phase == "death" else 1.0) / bowler_death_control
    wicket_prob = float(np.clip(base_wicket_prob, 0.005, 0.22))

    is_wicket = RNG.random() < wicket_prob

    # extras (wide/no-ball) small independent chance
    extras = 1 if RNG.random() < 0.06 else 0

    if is_wicket:
        return 0, True, extras

    # outcome distribution shaped by aggression_score
    aggression_score = np.clip(aggression_score, 0.05, 4.0)
    weights = np.array([
        3.0,                      # 0 (dot ball) baseline
        4.0 * (1 / aggression_score),   # 1
        1.2,                       # 2
        0.15,                      # 3
        1.8 * aggression_score,    # 4
        0.9 * aggression_score**1.5,  # 6
    ])
    weights = weights / weights.sum()
    runs = RNG.choice(OUTCOME_VALUES, p=weights)
    return int(runs), False, extras


def phase_of(over):
    if over < 6:
        return "powerplay"
    if over >= 16:
        return "death"
    return "middle"


def simulate_match(match_id):
    rows = []
    team1, team2 = RNG.choice(TEAMS, size=2, replace=False)
    venue = RNG.choice(VENUES)

    for inning, (batting_team, bowling_team) in enumerate(
        [(team1, team2), (team2, team1)], start=1
    ):
        order = list(RNG.choice(BATSMEN_LIST, size=11, replace=False))
        bowlers_used = list(RNG.choice(BOWLERS_LIST, size=6, replace=False))

        striker_idx = 0
        non_striker_idx = 1
        wickets_down = 0
        total_score = 0

        for over in range(20):
            bowler = bowlers_used[over % len(bowlers_used)]
            if wickets_down >= 10:
                break
            balls_this_over = 0
            ball_num = 0
            while ball_num < 6:
                if wickets_down >= 10:
                    break
                batsman = order[striker_idx]
                phase = phase_of(over)
                runs, is_wicket, extras = simulate_ball(
                    batsman, bowler, over, wickets_down, phase
                )
                runs_total = runs + extras

                rows.append({
                    "match_id": match_id,
                    "inning": inning,
                    "batting_team": batting_team,
                    "bowling_team": bowling_team,
                    "venue": venue,
                    "over": over,
                    "ball": ball_num + 1,
                    "batsman": batsman,
                    "non_striker": order[non_striker_idx],
                    "bowler": bowler,
                    "runs_batsman": runs,
                    "runs_extras": extras,
                    "runs_total": runs_total,
                    "is_wicket": int(is_wicket),
                    "dismissal_kind": "caught" if is_wicket else "",
                    "player_out": batsman if is_wicket else "",
                    "wickets_down_before": wickets_down,
                    "score_before": total_score,
                })

                total_score += runs_total
                if is_wicket:
                    wickets_down += 1
                    striker_idx = max(striker_idx, non_striker_idx) + 1
                    if striker_idx >= 11:
                        break
                elif extras == 0:
                    ball_num += 1
                    if runs % 2 == 1:
                        striker_idx, non_striker_idx = non_striker_idx, striker_idx
            if ball_num % 2 == 1:
                striker_idx, non_striker_idx = non_striker_idx, striker_idx
    return rows


def generate(n_matches=400, out_path=None):
    if out_path is None:
        out_path = Path(__file__).parent / "ball_by_ball.csv"
    all_rows = []
    for m in range(1, n_matches + 1):
        all_rows.extend(simulate_match(m))
    df = pd.DataFrame(all_rows)
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df):,} balls across {n_matches} matches -> {out_path}")
    return df


if __name__ == "__main__":
    generate()
