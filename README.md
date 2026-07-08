# Ball-by-Ball Cricket Outcome Predictor

Predicts what will happen on the next ball — 0/1/2/3/4/6 runs or a wicket —
given the batsman, bowler, over, ball, and match situation.

## How it works

```
data/generate_data.py      -> synthetic ball-by-ball dataset (swap for real data)
src/feature_engineering.py -> turns raw balls into leakage-free model features
src/train_model.py         -> trains a 7-class classifier, saves it to models/
src/predict.py              -> loads the trained model, predicts any hypothetical ball
```

**Target**: one of `{0, 1, 2, 3, 4, 6, W}` (W = wicket) — a probability
distribution, not a single guess, since cricket is inherently high-variance.
We report `expected_runs` and `wicket_probability` alongside the full
distribution.

**Model**: `sklearn.ensemble.HistGradientBoostingClassifier` — gradient
boosted trees with native categorical support (no dependency on
xgboost/lightgbm, though the code has a commented-out xgboost variant in
`train_model.py` if you have it installed and want to try it).

**Features** (all computed *before* the ball, no leakage):
- Batsman career form up to that point: strike rate, average, boundary %, dot %
- Bowler career form up to that point: economy, wicket rate, dot %
- Head-to-head: this exact batsman vs. this exact bowler, historically
- Match situation: over, ball, phase (powerplay/middle/death), wickets down,
  current run rate, balls remaining, score
- Context: venue, batting team, bowling team

## Quickstart

```bash
cd cricket_predictor

# 1. Generate demo data (or drop in your own CSV — see "Using real data" below)
python3 data/generate_data.py

# 2. Train
python3 src/train_model.py --csv data/ball_by_ball.csv

# 3. Predict any hypothetical ball
python3 src/predict.py \
  --batsman Batsman_05 --bowler Bowler_12 \
  --over 17 --ball 3 \
  --batting_team "Mumbai Titans" --bowling_team "Chennai Kings" \
  --venue "Wankhede Stadium" \
  --wickets_down 4 --score_before 142
```

Example output:
```
Predicted outcome distribution for this ball:
    1 run(s) :  41.0%  ####################
      WICKET :  29.3%  ##############
    0 run(s) :  12.6%  ######
    2 run(s) :   8.4%  ####
    4 run(s) :   5.9%  ##
    6 run(s) :   1.8%
    3 run(s) :   1.0%

Most likely single outcome : 1
Expected runs off this ball : 0.954
Wicket probability          : 29.26%
```

Or from Python:
```python
from src.predict import BallPredictor
p = BallPredictor()
result = p.predict_ball(
    batsman="Batsman_05", bowler="Bowler_12",
    over=17, ball=3,
    batting_team="Mumbai Titans", bowling_team="Chennai Kings",
    venue="Wankhede Stadium",
    wickets_down=4, score_before=142,
)
print(result)
```

## Using real data

The synthetic generator exists so this repo runs immediately with zero
setup. To use real matches, get any ball-by-ball dataset with these columns
(most public IPL/T20 ball-by-ball CSVs, e.g. from Kaggle, or cricsheet.org
data converted to CSV, already look like this):

| column | meaning |
|---|---|
| `match_id` | unique match identifier |
| `inning` | 1 or 2 |
| `batting_team`, `bowling_team` | team names |
| `venue` | ground name |
| `over` | 0-indexed over number |
| `ball` | ball number within the over (1-6) |
| `batsman`, `bowler` | player names |
| `runs_batsman` | runs scored off the bat this ball |
| `runs_extras` | wides/no-balls/byes this ball |
| `runs_total` | `runs_batsman + runs_extras` |
| `is_wicket` | 1/0 |
| `wickets_down_before` | wickets fallen before this ball |
| `score_before` | team total before this ball |

Then just run:
```bash
python3 src/train_model.py --csv path/to/your_real_data.csv
```
Everything else (features, training, prediction) works unchanged.

## Notes, caveats, and next steps

- **This is inherently a hard, high-entropy prediction problem.** Even expert
  commentators can't reliably call individual balls. The right way to judge
  the model is log-loss / calibration of the probability distribution, not
  raw accuracy — the code reports both, plus a class-prior baseline to beat.
- **Cold start**: brand-new players with no history fall back to
  league-average stats (all-zero career features), which the model handles
  fine since it saw plenty of low-sample-size players during training too.
- **Ideas to extend**:
  - Add ball-tracking / pitch-map features if you have them (line, length, speed)
  - Model extras (wide/no-ball) as a separate binary head
  - Add a second model for "runs in the rest of the over" or full-innings
    score projection by chaining ball predictions forward
  - Try `xgboost`/`lightgbm` or a small neural net with learned player
    embeddings instead of hand-engineered stats, if you have more data
  - Calibrate probabilities with `CalibratedClassifierCV` if you need very
    precise probabilities (e.g. for betting-market-style applications)
