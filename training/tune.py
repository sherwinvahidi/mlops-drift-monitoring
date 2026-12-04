"""
Hyperparameter search for the XGBoost model (run locally, occasionally, by hand).

Uses cross-validation on the TRAINING split only. The test split is never
touched here, so the test AUC that train.py reports stays an honest estimate.

Compares three models on the same CV folds:
  1. Logistic regression       (simple baseline)
  2. XGBoost, current params   (what train.py uses today)
  3. XGBoost, tuned params     (best from a random search)

Writes training/artifacts/best_params.json. Copy the winning params into
train.py by hand: the retraining lambda should never run a search.

Run from the project root:
    python training/tune.py
"""

import json
import time

from scipy.stats import randint, uniform
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# Reuse train.py's loader and split settings so both scripts see identical rows.
from train import OUTPUT_DIR, RANDOM_STATE, TEST_SIZE, load_data

N_ITER = 20      # random-search candidates; 20 x 3 folds = 60 fits
N_FOLDS = 3

# The params train.py uses today, so the comparison is apples to apples.
CURRENT_PARAMS = {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.1}

PARAM_DISTRIBUTIONS = {
    "max_depth": randint(3, 9),             # 3..8 (upper bound exclusive)
    "learning_rate": uniform(0.02, 0.18),   # uniform(loc, scale) -> [0.02, 0.20]
    "n_estimators": randint(100, 801),      # 100..800
    "min_child_weight": randint(1, 11),     # 1..10
    "subsample": uniform(0.6, 0.4),         # [0.6, 1.0]
    "colsample_bytree": uniform(0.6, 0.4),  # [0.6, 1.0]
}


def make_xgb(scale_pos_weight: float, **params) -> XGBClassifier:
    """XGBoost with the fixed settings every candidate shares."""
    return XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc",
        random_state=RANDOM_STATE,
        n_jobs=-1,          # XGBoost uses all cores for each fit...
        **params,
    )


def cv_auc(model, X, y, cv) -> float:
    """Mean ROC-AUC across the CV folds."""
    scores = cross_val_score(model, X, y, scoring="roc_auc", cv=cv, n_jobs=1)
    print(f"    fold AUCs: {[round(s, 4) for s in scores]}")
    return float(scores.mean())


def to_builtin(value):
    """numpy int64/float64 -> plain Python, so json.dump works."""
    return value.item() if hasattr(value, "item") else value


def main():
    start = time.time()

    X, y = load_data()
    # Same arguments as train.py -> same train rows. X_test is discarded on purpose.
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # 1. Logistic regression baseline. Scaling matters: BMI (12-98) and binary
    #    features (0/1) on very different scales slow down / skew the solver.
    print("\n[1/3] Logistic regression")
    logreg = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    logreg_auc = cv_auc(logreg, X_train, y_train, cv)
    print(f"    CV AUC: {logreg_auc:.4f}")

    # 2. XGBoost with the params train.py currently uses.
    print("\n[2/3] XGBoost, current params")
    current_auc = cv_auc(make_xgb(scale_pos_weight, **CURRENT_PARAMS), X_train, y_train, cv)
    print(f"    CV AUC: {current_auc:.4f}")

    # 3. Random search.
    print(f"\n[3/3] XGBoost random search ({N_ITER} candidates x {N_FOLDS} folds)")
    search = RandomizedSearchCV(
        make_xgb(scale_pos_weight),
        PARAM_DISTRIBUTIONS,
        n_iter=N_ITER,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,           # ...so the search runs one fit at a time (no oversubscription)
        verbose=1,
    )
    search.fit(X_train, y_train)
    best_params = {k: to_builtin(v) for k, v in search.best_params_.items()}
    tuned_auc = float(search.best_score_)

    # Summary
    print("\n" + "=" * 50)
    print(f"{'Logistic regression':28s} CV AUC {logreg_auc:.4f}")
    print(f"{'XGBoost (current)':28s} CV AUC {current_auc:.4f}")
    print(f"{'XGBoost (tuned)':28s} CV AUC {tuned_auc:.4f}  ({tuned_auc - current_auc:+.4f})")
    print("=" * 50)
    print("Best params (paste into train.py):")
    print(json.dumps(best_params, indent=2))

    # Top 5 candidates: if they're all within ~0.001, the exact choice doesn't matter.
    results = search.cv_results_
    ranked = sorted(range(len(results["rank_test_score"])),
                    key=lambda i: results["rank_test_score"][i])[:5]
    print("\nTop 5 candidates:")
    for i in ranked:
        print(f"  {results['mean_test_score'][i]:.4f} ± {results['std_test_score'][i]:.4f}"
              f"  {results['params'][i]}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "best_params.json", "w") as f:
        json.dump({
            "best_params": best_params,
            "cv_auc": {"logreg": logreg_auc, "xgb_current": current_auc, "xgb_tuned": tuned_auc},
            "n_iter": N_ITER,
            "n_folds": N_FOLDS,
        }, f, indent=2)

    print(f"\nDone in {(time.time() - start) / 60:.1f} min. Saved {OUTPUT_DIR / 'best_params.json'}")


if __name__ == "__main__":
    main()
