"""
Prediction interface.

Usage (from project root):

    python3 src/predict.py --batsman Batsman_05 --bowler Bowler_12 \
        --over 17 --ball 3 --batting_team "Mumbai Titans" \
        --bowling_team "Chennai Kings" --venue "Wankhede Stadium" \
        --wickets_down 4 --score_before 142

Or import and call predict_ball(...) directly from Python.
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.append(str(Path(__file__).parent))
from feature_engineering import (
    CATEGORICAL_COLS, NUMERIC_FEATURE_COLS, ALL_FEATURE_COLS,
    OUTCOME_CLASSES, compute_player_state, _phase,
)

MODELS_DIR = Path(__file__).parent.parent / "models"


class BallPredictor:
    def __init__(self, models_dir=MODELS_DIR):
        models_dir = Path(models_dir)
        with open(models_dir / "model.pkl", "rb") as f:
            self.model = pickle.load(f)
        with open(models_dir / "label_encoder.pkl", "rb") as f:
            self.label_encoder = pickle.load(f)
        with open(models_dir / "category_maps.json") as f:
            self.cat_maps = json.load(f)

        history = pd.read_csv(models_dir / "history.csv")
        self.state = compute_player_state(history)

    def _encode_cat(self, col, value):
        cats = self.cat_maps[col]
        if value in cats:
            return cats.index(value)
        # unseen category -> map to the "unknown" bucket the model saw at train time
        return len(cats)

    def build_feature_row(self, batsman, bowler, over, ball, batting_team,
                            bowling_team, venue, wickets_down=0, score_before=0):
        bat_stats = self.state["bat"].get(batsman, {
            "bat_career_balls": 0, "bat_career_sr": 0.0,
            "bat_career_avg_runs_per_dismissal": 0.0,
            "bat_career_boundary_pct": 0.0, "bat_career_dot_pct": 0.0,
        })
        bowl_stats = self.state["bowl"].get(bowler, {
            "bowl_career_balls": 0, "bowl_career_economy": 0.0,
            "bowl_career_wicket_rate": 0.0, "bowl_career_dot_pct": 0.0,
        })
        h2h_stats = self.state["h2h"].get((batsman, bowler), {
            "h2h_balls": 0, "h2h_runs_per_ball": 0.0, "h2h_dismissals": 0,
        })

        phase = _phase(over)
        balls_remaining = max((20 - over) * 6 - (ball - 1), 0)
        balls_bowled = over * 6 + (ball - 1)
        current_run_rate = (score_before / (balls_bowled / 6.0)) if balls_bowled > 0 else 0.0

        row = {
            "batsman": self._encode_cat("batsman", batsman),
            "bowler": self._encode_cat("bowler", bowler),
            "venue": self._encode_cat("venue", venue),
            "batting_team": self._encode_cat("batting_team", batting_team),
            "bowling_team": self._encode_cat("bowling_team", bowling_team),
            "phase": self._encode_cat("phase", phase),
            "over": over,
            "ball": ball,
            "wickets_down_before": wickets_down,
            "score_before": score_before,
            "balls_remaining": balls_remaining,
            "current_run_rate": current_run_rate,
            **bat_stats,
            **bowl_stats,
            **h2h_stats,
        }
        return pd.DataFrame([row])[ALL_FEATURE_COLS]

    def predict_ball(self, batsman, bowler, over, ball, batting_team,
                       bowling_team, venue, wickets_down=0, score_before=0):
        X = self.build_feature_row(
            batsman, bowler, over, ball, batting_team, bowling_team,
            venue, wickets_down, score_before,
        )
        proba = self.model.predict_proba(X)[0]
        classes = self.label_encoder.classes_
        dist = {c: float(p) for c, p in zip(classes, proba)}
        # expected runs (excludes wicket, treats W as 0 runs off the bat)
        expected_runs = sum(int(c) * p for c, p in dist.items() if c != "W")
        most_likely = max(dist, key=dist.get)
        return {
            "probabilities": dist,
            "most_likely_outcome": most_likely,
            "expected_runs_this_ball": round(expected_runs, 3),
            "wicket_probability": round(dist["W"], 4),
        }


def _pretty_print(result):
    print("\nPredicted outcome distribution for this ball:")
    for outcome, p in sorted(result["probabilities"].items(), key=lambda kv: -kv[1]):
        label = "WICKET" if outcome == "W" else f"{outcome} run(s)"
        bar = "#" * int(p * 50)
        print(f"  {label:>10} : {p*100:5.1f}%  {bar}")
    print(f"\nMost likely single outcome : {result['most_likely_outcome']}")
    print(f"Expected runs off this ball : {result['expected_runs_this_ball']}")
    print(f"Wicket probability          : {result['wicket_probability']*100:.2f}%")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--batsman", required=True)
    parser.add_argument("--bowler", required=True)
    parser.add_argument("--over", type=int, required=True, help="0-indexed over number (0-19)")
    parser.add_argument("--ball", type=int, required=True, help="ball within the over (1-6)")
    parser.add_argument("--batting_team", required=True)
    parser.add_argument("--bowling_team", required=True)
    parser.add_argument("--venue", required=True)
    parser.add_argument("--wickets_down", type=int, default=0)
    parser.add_argument("--score_before", type=int, default=0)
    args = parser.parse_args()

    predictor = BallPredictor()
    result = predictor.predict_ball(
        args.batsman, args.bowler, args.over, args.ball,
        args.batting_team, args.bowling_team, args.venue,
        args.wickets_down, args.score_before,
    )
    _pretty_print(result)
