"""
tune_hyperparameters.py

Purpose
-------
Perform hyperparameter optimization for the Random Forest baseline IDS using
RandomizedSearchCV (with option to use GridSearchCV). Results are saved for
reproducibility and reporting.

Outputs
-------
- models/rf_best.joblib        : Best estimator saved
- results/rf_cv_results.csv    : DataFrame of CV results (one row per candidate)
- results/rf_best_params.json  : Best hyperparameter set (JSON)

Usage
-----
From project root (recommended):
    conda activate mqtt-ids
    python -m src.tune_hyperparameters

You can tune the runtime by changing `n_iter` or `sample_frac`.
"""

import json
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import make_scorer, f1_score
from scipy.stats import randint

# local import (preprocessing)
from src.preprocess_dataset import load_and_preprocess_dataset

# -----------------------
# Configuration / params
# -----------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "dataset" / "MQTTEEB-D_cleaned_data.csv"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

RANDOM_STATE = 42
CV_FOLDS = 5

# Tune-time controls
N_ITER = 20
SAMPLE_FRAC = 1.0

# RandomForest baseline search space
param_dist = {
    "n_estimators": randint(50, 300),
    "max_depth": [None] + list(randint(5, 50).rvs(8)),
    "max_features": ["sqrt", "log2", None, 0.3, 0.5],
    "min_samples_split": randint(2, 11),
    "min_samples_leaf": randint(1, 6),
    "criterion": ["gini", "entropy"]
}

# -----------------------
# Utility / helpers
# -----------------------
def ensure_dirs():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def save_cv_results(cv, out_csv: Path):
    """Save cv.cv_results_ as a readable CSV (expands param dicts)."""
    df = pd.DataFrame(cv.cv_results_)
    params_df = pd.json_normalize(df["params"])
    df = pd.concat([df.drop(columns=["params"]), params_df], axis=1)
    df.to_csv(out_csv, index=False)

def convert_params_to_serializable(params: dict) -> dict:
    """
    Convert numpy types (e.g. int64) to Python built-ins for safe JSON serialization.
    """
    serializable_params = {}
    for k, v in params.items():
        if isinstance(v, (np.integer,)):
            serializable_params[k] = int(v)
        elif isinstance(v, (np.floating,)):
            serializable_params[k] = float(v)
        else:
            serializable_params[k] = v
    return serializable_params

# -----------------------
# Main procedure
# -----------------------
def main():
    start_time = time.time()
    print("=== Hyperparameter tuning: RandomForest (RandomizedSearchCV) ===")
    print("Loading and preprocessing dataset (this may take a while)...")

    X, y = load_and_preprocess_dataset(
        str(DATA_PATH),
        label_col="label",
        smote=True,
        random_state=RANDOM_STATE
    )

    if SAMPLE_FRAC < 1.0:
        print(f"Subsampling dataset to {SAMPLE_FRAC*100:.1f}% for faster search...")
        X_train_sub, _, y_train_sub, _ = train_test_split(
            X, y, train_size=SAMPLE_FRAC, stratify=y, random_state=RANDOM_STATE
        )
        X_search, y_search = X_train_sub, y_train_sub
        print("Subsample shape:", X_search.shape)
    else:
        X_search, y_search = X, y
        print("Using full preprocessed dataset shape:", X_search.shape)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scorer = make_scorer(f1_score, average="weighted")

    base_clf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)

    print(f"Starting RandomizedSearchCV (n_iter={N_ITER}, cv={CV_FOLDS}) ...")
    rnd_search = RandomizedSearchCV(
        estimator=base_clf,
        param_distributions=param_dist,
        n_iter=N_ITER,
        scoring=scorer,
        cv=cv,
        verbose=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        return_train_score=True
    )

    rnd_search.fit(X_search, y_search)

    ensure_dirs()
    timestamp = int(time.time())
    best_model_path = MODELS_DIR / f"rf_best_{timestamp}.joblib"
    cv_results_path = RESULTS_DIR / f"rf_cv_results_{timestamp}.csv"
    best_params_path = RESULTS_DIR / f"rf_best_params_{timestamp}.json"

    print("Saving best estimator to:", best_model_path)
    joblib.dump(rnd_search.best_estimator_, best_model_path)

    print("Saving CV results to:", cv_results_path)
    save_cv_results(rnd_search, cv_results_path)

    print("Saving best parameters to:", best_params_path)
    best_params_serializable = convert_params_to_serializable(rnd_search.best_params_)
    with open(best_params_path, "w") as fh:
        json.dump(best_params_serializable, fh, indent=2)

    elapsed = time.time() - start_time
    print(f"\nRandomized search completed in {elapsed/60:.2f} minutes.")
    print("Best weighted-F1 (cv):", rnd_search.best_score_)
    print("Best params:", best_params_serializable)
    print("Artifacts saved in:", MODELS_DIR, "and", RESULTS_DIR)

if __name__ == "__main__":
    main()
