"""Train, tune and compare Logistic Regression, Decision Tree and Random Forest.

Usage:  python -m src.train_model
Method:
  * Stratified 80/20 train/test split (test set is untouched until evaluate_model.py)
  * Full sklearn Pipeline per model: FeatureAdder -> preprocessing -> classifier
  * GridSearchCV, 5-fold stratified CV, ROC-AUC as the selection metric
  * Class imbalance (11.7% positives) is handled by treating `class_weight` as a tuned
    hyperparameter: it is only kept if cross-validation shows it helps.
  * Best model is chosen on CROSS-VALIDATION ROC-AUC (never on test data / accuracy).
  * Decision threshold is tuned on out-of-fold TRAIN predictions to maximise F1.
"""
import json
import platform
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import (BEST_MODEL_PATH, CANDIDATES_DIR, CLEAN_CSV, METADATA_PATH, MODELS_DIR,
                        PREPROCESSOR_PATH, RANDOM_STATE, REPORTS_DIR)
from src.feature_engineering import CATEGORICAL, FEATURES, FeatureAdder, build_preprocessor, get_train_test

SCORING = {"roc_auc": "roc_auc", "average_precision": "average_precision",
           "f1": "f1", "precision": "precision", "recall": "recall"}


def slug(name: str) -> str:
    return name.lower().replace(" ", "_")


def make_pipeline(model, scale: bool) -> Pipeline:
    return Pipeline([("features", FeatureAdder()), ("prep", build_preprocessor(scale)), ("model", model)])


def get_candidates() -> dict:
    """name -> (pipeline, param_grid)."""
    return {
        "Logistic Regression": (
            make_pipeline(LogisticRegression(max_iter=3000, random_state=RANDOM_STATE), scale=True),
            {"model__C": [0.01, 0.1, 1, 10], "model__class_weight": [None, "balanced"]},
        ),
        "Decision Tree": (
            make_pipeline(DecisionTreeClassifier(random_state=RANDOM_STATE), scale=False),
            {"model__max_depth": [4, 6, 8, 10], "model__min_samples_leaf": [20, 50, 100],
             "model__class_weight": [None, "balanced"]},
        ),
        "Random Forest": (
            make_pipeline(RandomForestClassifier(n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1), scale=False),
            {"model__max_depth": [8, 14], "model__min_samples_leaf": [5, 20],
             "model__class_weight": [None, "balanced_subsample"]},
        ),
    }


def tune_threshold(pipeline, X_train, y_train, cv) -> tuple[float, float]:
    """Pick the probability threshold that maximises F1 on out-of-fold training predictions."""
    proba = cross_val_predict(clone(pipeline), X_train, y_train, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    grid = np.arange(0.05, 0.96, 0.01)
    scores = [f1_score(y_train, proba >= t) for t in grid]
    best = int(np.argmax(scores))
    return float(round(grid[best], 2)), float(scores[best])


def run() -> dict:
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CLEAN_CSV)
    X_train, X_test, y_train, y_test = get_train_test(df)
    print(f"[train] train={len(X_train)} test={len(X_test)} | positive rate train={y_train.mean():.4f} "
          f"test={y_test.mean():.4f} | features={len(FEATURES)} (duration excluded)")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    summary = {}
    for name, (pipe, grid) in get_candidates().items():
        t0 = time.time()
        gs = GridSearchCV(pipe, grid, scoring=SCORING, refit="roc_auc", cv=cv, n_jobs=1, return_train_score=False)
        gs.fit(X_train, y_train)
        i = gs.best_index_
        thr, oof_f1 = tune_threshold(gs.best_estimator_, X_train, y_train, cv)
        summary[name] = {
            "best_params": {k.replace("model__", ""): v for k, v in gs.best_params_.items()},
            "cv_roc_auc": float(gs.cv_results_["mean_test_roc_auc"][i]),
            "cv_roc_auc_std": float(gs.cv_results_["std_test_roc_auc"][i]),
            "cv_average_precision": float(gs.cv_results_["mean_test_average_precision"][i]),
            "cv_f1_at_0.5": float(gs.cv_results_["mean_test_f1"][i]),
            "cv_precision_at_0.5": float(gs.cv_results_["mean_test_precision"][i]),
            "cv_recall_at_0.5": float(gs.cv_results_["mean_test_recall"][i]),
            "tuned_threshold": thr,
            "oof_f1_at_tuned_threshold": oof_f1,
            "n_param_combinations": int(len(gs.cv_results_["params"])),
            "fit_seconds": round(time.time() - t0, 1),
        }
        joblib.dump(gs.best_estimator_, CANDIDATES_DIR / f"{slug(name)}.joblib", compress=3)
        pd.DataFrame(gs.cv_results_).to_csv(REPORTS_DIR / f"gridsearch_{slug(name)}.csv", index=False)
        print(f"[train] {name}: CV ROC-AUC={summary[name]['cv_roc_auc']:.4f} "
              f"params={summary[name]['best_params']} thr={thr} ({summary[name]['fit_seconds']}s)")

    best_name = max(summary, key=lambda n: summary[n]["cv_roc_auc"])
    best_pipe = joblib.load(CANDIDATES_DIR / f"{slug(best_name)}.joblib")
    joblib.dump(best_pipe, BEST_MODEL_PATH, compress=3)
    joblib.dump(best_pipe.named_steps["prep"], PREPROCESSOR_PATH)

    metadata = {
        "model_name": best_name,
        "selection_rule": "highest 5-fold CV ROC-AUC on the training set",
        "best_params": summary[best_name]["best_params"],
        "decision_threshold": summary[best_name]["tuned_threshold"],
        "threshold_rule": "maximises F1 on out-of-fold training predictions",
        "base_rate_train": float(y_train.mean()),
        "features": FEATURES,
        "categorical_features": CATEGORICAL,
        "excluded_features": {"duration": "call length is unknown before the call (data leakage)"},
        "random_state": RANDOM_STATE,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"sklearn": sklearn.__version__, "pandas": pd.__version__, "python": platform.python_version()},
        "cv_summary": summary,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    (REPORTS_DIR / "cv_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[train] BEST MODEL (by CV ROC-AUC): {best_name} -> {BEST_MODEL_PATH}")
    return metadata


if __name__ == "__main__":
    run()
