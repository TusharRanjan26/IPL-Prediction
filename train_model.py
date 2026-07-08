"""
Trains a ball-by-ball outcome classifier.

Model: sklearn HistGradientBoostingClassifier
  - Chosen because it natively supports categorical features (no need for
    one-hot encoding of hundreds of player names) and is a very strong
    gradient-boosted-trees implementation built into scikit-learn, so it
    needs no extra dependencies. Swap in xgboost/lightgbm later if you like
    (see the commented-out block below) -- the rest of the pipeline is
    library-agnostic.

Split strategy: by match_id (not random row split!) so that no information
from a match "leaks" between train and test -- this mirrors how the model
would actually be used (predicting future matches it has never seen).

Target: 7-class classification over {0,1,2,3,4,6,W}.
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

import sys
sys.path.append(str(Path(__file__).parent))
from feature_engineering import (
    build_features, CATEGORICAL_COLS, NUMERIC_FEATURE_COLS,
    ALL_FEATURE_COLS, OUTCOME_CLASSES,
)

MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)


def load_and_prepare(csv_path):
    df = pd.read_csv(csv_path)
    df = build_features(df)
    return df


def train(csv_path="data/ball_by_ball.csv", test_frac=0.2):
    df = load_and_prepare(csv_path)

    matches = df["match_id"].unique()
    rng = np.random.default_rng(0)
    rng.shuffle(matches)
    n_test = int(len(matches) * test_frac)
    test_matches = set(matches[:n_test])

    train_df = df[~df["match_id"].isin(test_matches)]
    test_df = df[df["match_id"].isin(test_matches)]
    print(f"Train balls: {len(train_df):,} | Test balls: {len(test_df):,} "
          f"| Train matches: {len(matches) - n_test} | Test matches: {n_test}")

    X_train = train_df[ALL_FEATURE_COLS]
    X_test = test_df[ALL_FEATURE_COLS]

    label_encoder = LabelEncoder()
    label_encoder.fit(OUTCOME_CLASSES)
    y_train = label_encoder.transform(train_df["outcome"])
    y_test = label_encoder.transform(test_df["outcome"])

    cat_indices = [ALL_FEATURE_COLS.index(c) for c in CATEGORICAL_COLS]

    # HistGradientBoostingClassifier needs categorical columns as non-negative
    # integer codes; we let pandas category codes handle that, with -1 (unseen)
    # mapped to a dedicated "unknown" code.
    def encode_categoricals(X):
        X = X.copy()
        for c in CATEGORICAL_COLS:
            X[c] = X[c].cat.codes  # -1 for unseen/NaN, HGB handles negative as separate bin only if we shift
            X[c] = X[c].where(X[c] >= 0, other=X[c].max() + 1 if X[c].max() >= 0 else 0)
        return X

    X_train_enc = encode_categoricals(X_train)
    X_test_enc = encode_categoricals(X_test)

    model = HistGradientBoostingClassifier(
        max_iter=300,
        max_depth=6,
        learning_rate=0.06,
        l2_regularization=0.5,
        categorical_features=cat_indices,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=42,
    )

    print("Training HistGradientBoostingClassifier ...")
    model.fit(X_train_enc, y_train)

    # ---- XGBoost alternative (uncomment if xgboost is installed) ----
    # import xgboost as xgb
    # model = xgb.XGBClassifier(
    #     n_estimators=400, max_depth=6, learning_rate=0.05,
    #     objective="multi:softprob", num_class=len(OUTCOME_CLASSES),
    #     enable_categorical=True, tree_method="hist",
    # )
    # model.fit(X_train, y_train)   # xgboost can take the raw category dtype directly
    # -------------------------------------------------------------------

    proba = model.predict_proba(X_test_enc)
    preds = model.predict(X_test_enc)

    ll = log_loss(y_test, proba, labels=list(range(len(OUTCOME_CLASSES))))
    acc = accuracy_score(y_test, preds)
    print(f"\nTest log-loss: {ll:.4f}  (random-guess baseline: {np.log(len(OUTCOME_CLASSES)):.4f})")
    print(f"Test accuracy: {acc:.4f}")
    print("\nClassification report:")
    print(classification_report(
        y_test, preds, target_names=label_encoder.classes_, zero_division=0
    ))

    # naive baseline for comparison: always predict class priors
    priors = np.bincount(y_train, minlength=len(OUTCOME_CLASSES)) / len(y_train)
    baseline_proba = np.tile(priors, (len(y_test), 1))
    baseline_ll = log_loss(y_test, baseline_proba, labels=list(range(len(OUTCOME_CLASSES))))
    print(f"Baseline (class-prior) log-loss: {baseline_ll:.4f}  <- model should beat this")

    # save artifacts
    with open(MODELS_DIR / "model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(MODELS_DIR / "label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)

    # save category maps so predict.py can encode new inputs consistently
    cat_maps = {c: list(df[c].cat.categories) for c in CATEGORICAL_COLS}
    with open(MODELS_DIR / "category_maps.json", "w") as f:
        json.dump(cat_maps, f)

    # save full history (with engineered outcome col) for computing player state at inference
    df.to_csv(MODELS_DIR / "history.csv", index=False)

    metrics = {"test_log_loss": ll, "test_accuracy": acc, "baseline_log_loss": baseline_ll}
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved model + artifacts to {MODELS_DIR}/")
    return model, label_encoder, metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/ball_by_ball.csv")
    args = parser.parse_args()
    train(args.csv)
