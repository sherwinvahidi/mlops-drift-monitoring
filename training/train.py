"""
Offline training script (run once, locally). Also imported by the retraining lambda,
so both use the same params, training code, and baseline format.

Produces in training/artifacts/ (uploaded to s3://<bucket>/models/v1/):
  - model.json           the trained XGBoost model (native format)
  - baseline_stats.json  per-feature training distributions, used by the
                         drift lambda to compute PSI against live traffic
  - metrics.json         test-set metrics
And training/data/train.csv (uploaded to s3://<bucket>/data/): the training split,
which the retraining lambda combines with newly labeled data.

Run from the project root:
    python training/train.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
from xgboost import XGBClassifier

# ---- Config -----------------------------------------------------------------
OUTPUT_DIR = Path(__file__).parent / "artifacts"
DATA_DIR = Path(__file__).parent / "data"
TARGET = "Diabetes_binary"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CONTINUOUS_THRESHOLD = 20   
N_BINS = 10      

XGB_PARAMS = {
    "n_estimators": 140,
    "max_depth": 4,
    "learning_rate": 0.13,
    "min_child_weight": 7,
    "subsample": 0.97,
    "colsample_bytree": 0.92,
}


def load_data():
    """Fetch the CDC Diabetes Health Indicators dataset (UCI id 891)."""
    # Imported here, not at the top: the retraining lambda imports this file
    # but never downloads from UCI, so its image doesn't need ucimlrepo.
    from ucimlrepo import fetch_ucirepo

    dataset = fetch_ucirepo(id=891)
    X = dataset.data.features
    y = dataset.data.targets.values.ravel()
    print(f"X shape: {X.shape}, positive rate: {y.mean():.3f}")
    return X, y


def train_model(X_train, y_train):
    y_train_pos = (y_train == 1).sum()
    y_train_neg = (y_train == 0).sum()
    scale_pos_weight = y_train_neg / y_train_pos
    model = XGBClassifier(**XGB_PARAMS, scale_pos_weight=scale_pos_weight, eval_metric="auc", random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X_train, y_train)
    return model

def evaluate(model, X_test, y_test):
    """Return metrics that are meaningful for an imbalanced (~14% positive) target."""
    prob = model.predict_proba(X_test)[:, 1]
    pred = model.predict(X_test)
                         
    auc = roc_auc_score(y_test, prob)
    accuracy = accuracy_score(y_test, pred)
    baseline_accuracy = 1 - y_test.mean()

    metrics = {
        "roc_auc": float(auc),
        "accuracy": float(accuracy),
        "baseline_accuracy": float(baseline_accuracy),
    }

    print(metrics)
    return metrics


def continuous_stats(values):
   edges = np.quantile(values, np.linspace(0, 1, N_BINS + 1))
   edges = np.unique(edges)
   edges[0] = -np.inf
   edges[-1] = np.inf

   counts, _ = np.histogram(values, bins=edges)
   proportions = counts / counts.sum()

   return {
       "bin_edges": [None if np.isinf(e) else float(e) for e in edges],
        "proportions": [float(p) for p in proportions],
   }


def categorical_stats(values):
    """Proportion of training rows per category."""
    proportions = values.value_counts(normalize=True).sort_index()
    return {
        "proportions": {str(int(k)): float(v) for k, v in proportions.items()}
    }


def compute_baseline(X_train, train_probs):
    """Build the baseline_stats dict for every feature, plus the prediction baseline."""
    baseline = {}
    for col in X_train.columns:
        if X_train[col].nunique() > CONTINUOUS_THRESHOLD:
            stats = continuous_stats(X_train[col])
            stats["type"] = "continuous"
        else:
            stats = categorical_stats(X_train[col])
            stats["type"] = "categorical"
        baseline[col] = stats
        print(f"{col:22s} {stats['type']}")
    
    train_preds = (train_probs >= 0.5).astype(int)
    baseline["_prediction"] = {"positive_rate": float(train_preds.mean())}
    return baseline


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    model = train_model(X_train, y_train)
    metrics = evaluate(model, X_test, y_test)

    train_probs = model.predict_proba(X_train)[:, 1]
    baseline = compute_baseline(X_train, train_probs)
    baseline["_features"] = list(X_train.columns)

    model.save_model(str(OUTPUT_DIR / "model.json"))
    with open(OUTPUT_DIR / "baseline_stats.json", "w") as f:
        json.dump(baseline, f, indent=2)
    with open(OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # The training split, for the retraining lambda (original data + new labels).
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    X_train.assign(**{TARGET: y_train}).to_csv(DATA_DIR / "train.csv", index=False)

    print(f"Saved model, baseline, and metrics to {OUTPUT_DIR}; training split to {DATA_DIR}")

if __name__ == "__main__":
    main()
