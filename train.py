"""Train and evaluate stress-score classifiers on `features_stress.csv`.

Trains Random Forest and Gradient Boosting classifiers across two label
schemes (10-class and 3-class) and two feature schemes (raw and per-subject
z-scored) using subject-level cross-validation. Models are tuned with
``RandomizedSearchCV`` and the best fits are persisted to ``models/`` along
with the exact feature column list so the frozen pipelines can later be
applied to the wearable exam-stress dataset.

Run via::

    ./.venv/bin/python train.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn import set_config
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import (
    GroupKFold,
    RandomizedSearchCV,
    StratifiedGroupKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
FEATURES_CSV = PROJECT_ROOT / "features_stress.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

RANDOM_STATE = 0
N_OUTER_SPLITS = 5
N_INNER_SPLITS = 5
N_ITER_SEARCH = 50
N_PERMUTATION_REPEATS = 10

FEATURE_PREFIXES = ("eda_", "temp_", "hr_", "ibi_", "hrv_", "bvp_", "acc_")

# Enable metadata routing so sample_weight passed to RandomizedSearchCV.fit
# is split along inner folds and forwarded to the GradientBoosting step.
set_config(enable_metadata_routing=True)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_features(path: Path = FEATURES_CSV, min_label_std: float = 0.8) -> tuple[pd.DataFrame, list[str], list[str]]:
    df = pd.read_csv(path)
    if "is_valid" in df.columns and not df["is_valid"].all():
        df = df[df["is_valid"]].reset_index(drop=True)
    
    label_std = df.groupby("subject")["stress_score_raw"].transform("std")
    n_before = df["subject"].nunique()
    df = df[label_std >= min_label_std].reset_index(drop=True)
    print(f"Flat-responder filter: {df['subject'].nunique()} of {n_before} subjects kept")

    raw_features = [
        c for c in df.columns
        if any(c.startswith(p) for p in FEATURE_PREFIXES) and not c.endswith("_z")
    ]
    z_features = [f"{c}_z" for c in raw_features]
    missing_z = [c for c in z_features if c not in df.columns]
    if missing_z:
        raise ValueError(f"Expected z-scored columns missing from CSV: {missing_z[:5]} ...")
    return df, raw_features, z_features


# ---------------------------------------------------------------------------
# Pipeline factories and search spaces
# ---------------------------------------------------------------------------

def make_rf_pipeline() -> Pipeline:
    clf = RandomForestClassifier(
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", clf),
    ])


def make_gb_pipeline() -> Pipeline:
    clf = GradientBoostingClassifier(random_state=RANDOM_STATE)
    # Allow sample_weight to be routed through the pipeline during CV.
    clf.set_fit_request(sample_weight=True)
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", clf),
    ])


RF_PARAM_DIST: dict[str, list] = {
    "clf__n_estimators": [200, 400, 600, 800],
    "clf__max_depth": [None, 6, 10, 16, 24],
    "clf__min_samples_leaf": [1, 2, 4, 8],
    "clf__max_features": ["sqrt", 0.3, 0.5],
}

GB_PARAM_DIST: dict[str, list] = {
    "clf__n_estimators": [100, 200, 400],
    "clf__max_depth": [2, 3, 4, 5],
    "clf__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "clf__subsample": [0.6, 0.8, 1.0],
}


ALGORITHMS: dict[str, dict] = {
    "rf": {"factory": make_rf_pipeline, "param_dist": RF_PARAM_DIST, "uses_sample_weight": False},
    "gb": {"factory": make_gb_pipeline, "param_dist": GB_PARAM_DIST, "uses_sample_weight": True},
}

LABEL_SCHEMES: dict[str, str] = {
    "class3": "stress_class_3",
}


# ---------------------------------------------------------------------------
# Cross-validated evaluation
# ---------------------------------------------------------------------------

def _build_search(factory, param_dist) -> RandomizedSearchCV:
    inner = StratifiedGroupKFold(n_splits=N_INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    return RandomizedSearchCV(
        estimator=factory(),
        param_distributions=param_dist,
        n_iter=N_ITER_SEARCH,
        scoring="f1_macro",
        cv=inner,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        refit=True,
        error_score="raise",
        verbose=2
    )


def evaluate_config(
    df: pd.DataFrame,
    feat_cols: list[str],
    label_col: str,
    factory,
    param_dist: dict,
    uses_sample_weight: bool,
    config_name: str,
) -> dict:
    """Run nested subject-level CV and pool predictions across outer folds."""

    X = df[feat_cols].to_numpy(dtype=float)
    y = df[label_col].to_numpy()
    groups = df["subject"].to_numpy()

    outer = StratifiedGroupKFold(
        n_splits=N_OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )

    pooled_true: list = []
    pooled_pred: list = []
    fold_records: list[dict] = []

    for fold_idx, (train_idx, val_idx) in enumerate(outer.split(X, y, groups=groups)):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]
        groups_tr = groups[train_idx]
        
        search = _build_search(factory, param_dist)
        
        fit_kwargs: dict = {"groups": groups_tr}
        if uses_sample_weight:
            sw_tr = compute_sample_weight("balanced", y_tr)
            fit_kwargs["sample_weight"] = sw_tr

        t0 = time.time()
        search.fit(X_tr, y_tr, **fit_kwargs)
        elapsed = time.time() - t0

        y_pred = search.predict(X_val)
        pooled_true.extend(y_val.tolist())
        pooled_pred.extend(y_pred.tolist())

        fold_records.append({
            "fold": fold_idx,
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "best_params": {k: _to_jsonable(v) for k, v in search.best_params_.items()},
            "inner_best_f1_macro": float(search.best_score_),
            "elapsed_s": float(elapsed),
        })
        print(
            f"  [{config_name}] fold {fold_idx + 1}/{N_OUTER_SPLITS} "
            f"inner_f1_macro={search.best_score_:.4f} "
            f"elapsed={elapsed:.1f}s"
        )

    return {
        "y_true": np.array(pooled_true),
        "y_pred": np.array(pooled_pred),
        "fold_records": fold_records,
    }


# ---------------------------------------------------------------------------
# Metrics and reporting
# ---------------------------------------------------------------------------

def report_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_col: str,
    config_name: str,
) -> dict:
    """Compute headline metrics, write text + confusion-matrix reports."""

    classes = sorted(np.unique(np.concatenate([y_true, y_pred])).tolist())

    metrics: dict = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "n_samples": int(len(y_true)),
        "classes": [_to_jsonable(c) for c in classes],
    }

    cls_report = classification_report(
        y_true, y_pred, labels=classes, output_dict=True, zero_division=0
    )
    metrics["classification_report"] = _jsonable_dict(cls_report)

    cm = confusion_matrix(y_true, y_pred, labels=classes)
    metrics["confusion_matrix"] = cm.tolist()

    if label_col == "stress_class_10":
        y_true_int = y_true.astype(int)
        y_pred_int = y_pred.astype(int)
        metrics["mae"] = float(np.mean(np.abs(y_pred_int - y_true_int)))
        metrics["off_by_one_accuracy"] = float(
            np.mean(np.abs(y_pred_int - y_true_int) <= 1)
        )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    text_path = REPORTS_DIR / f"{config_name}.txt"
    cm_path = REPORTS_DIR / f"{config_name}_confusion.csv"

    with text_path.open("w") as fh:
        fh.write(f"Config: {config_name}\n")
        fh.write(f"Label column: {label_col}\n")
        fh.write(f"N samples: {metrics['n_samples']}\n\n")
        fh.write(f"Accuracy:           {metrics['accuracy']:.4f}\n")
        fh.write(f"Balanced accuracy:  {metrics['balanced_accuracy']:.4f}\n")
        fh.write(f"Macro F1:           {metrics['f1_macro']:.4f}\n")
        fh.write(f"Weighted F1:        {metrics['f1_weighted']:.4f}\n")
        if "mae" in metrics:
            fh.write(f"MAE (int label):    {metrics['mae']:.4f}\n")
            fh.write(f"Off-by-one acc:     {metrics['off_by_one_accuracy']:.4f}\n")
        fh.write("\nPer-class precision / recall / F1:\n")
        fh.write(
            classification_report(y_true, y_pred, labels=classes, zero_division=0)
        )
        fh.write("\nConfusion matrix (rows=true, cols=pred):\n")
        fh.write("labels: " + ", ".join(str(c) for c in classes) + "\n")
        for row in cm:
            fh.write("  " + " ".join(f"{v:5d}" for v in row) + "\n")

    cm_df = pd.DataFrame(cm, index=classes, columns=classes)
    cm_df.index.name = "true"
    cm_df.columns.name = "pred"
    cm_df.to_csv(cm_path)

    return metrics


# ---------------------------------------------------------------------------
# Persistence and feature importance
# ---------------------------------------------------------------------------

def fit_final_model(
    df: pd.DataFrame,
    feat_cols: list[str],
    label_col: str,
    factory,
    best_params: dict,
    uses_sample_weight: bool,
) -> Pipeline:
    """Refit a fresh pipeline on the full dataset with the chosen hyperparams."""

    X = df[feat_cols].to_numpy(dtype=float)
    y = df[label_col].to_numpy()

    pipe = factory()
    pipe.set_params(**best_params)

    fit_kwargs: dict = {}
    if uses_sample_weight:
        fit_kwargs["sample_weight"] = compute_sample_weight("balanced", y)
    pipe.fit(X, y, **fit_kwargs)
    return pipe


def write_feature_importance(
    fitted_models: dict,
    df: pd.DataFrame,
    out_path: Path = REPORTS_DIR / "feature_importance.csv",
) -> None:
    """Compile Gini + permutation importance across every fitted model."""

    rows: list[dict] = []
    for model_key, info in fitted_models.items():
        pipe: Pipeline = info["pipeline"]
        feat_cols: list[str] = info["feature_columns"]
        label_col: str = info["label_column"]

        X = df[feat_cols].to_numpy(dtype=float)
        y = df[label_col].to_numpy()

        gini = pipe.named_steps["clf"].feature_importances_

        perm = permutation_importance(
            pipe,
            X,
            y,
            n_repeats=N_PERMUTATION_REPEATS,
            scoring="f1_macro",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

        for i, feat in enumerate(feat_cols):
            rows.append({
                "model_key": model_key,
                "feature": feat,
                "importance_gini": float(gini[i]),
                "importance_permutation_mean": float(perm.importances_mean[i]),
                "importance_permutation_std": float(perm.importances_std[i]),
            })

        print(f"  feature importance done for {model_key}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------

def _to_jsonable(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _jsonable_dict(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[str(k)] = _jsonable_dict(v)
        else:
            out[str(k)] = _to_jsonable(v)
    return out


def _pick_best_params(fold_records: list[dict]) -> dict:
    best = max(fold_records, key=lambda r: r["inner_best_f1_macro"])
    return dict(best["best_params"])

# ---------------------------------------------------------------------------
# Top-level orchestration
# ---------------------------------------------------------------------------

def run_all() -> None:
    df, raw_features, z_features = load_features()
    print(f"Loaded {len(df)} rows, {len(raw_features)} raw features, {len(z_features)} z features")
    print(f"Subjects: {df['subject'].nunique()}")

    feature_schemes: dict[str, list[str]] = {"raw": raw_features, "z": z_features}

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict] = {}
    fitted_models: dict[str, dict] = {}

    for algo_key, algo_cfg in ALGORITHMS.items():
        for label_key, label_col in LABEL_SCHEMES.items():
            for feat_key, feat_cols in feature_schemes.items():
                config_name = f"{algo_key}_{label_key}_{feat_key}"
                print(f"\n=== {config_name} ===")
                t0 = time.time()

                cv_out = evaluate_config(
                    df=df,
                    feat_cols=feat_cols,
                    label_col=label_col,
                    factory=algo_cfg["factory"],
                    param_dist=algo_cfg["param_dist"],
                    uses_sample_weight=algo_cfg["uses_sample_weight"],
                    config_name=config_name,
                )
                metrics = report_metrics(
                    cv_out["y_true"], cv_out["y_pred"], label_col, config_name
                )

                best_params = _pick_best_params(cv_out["fold_records"])
                final_pipe = fit_final_model(
                    df=df,
                    feat_cols=feat_cols,
                    label_col=label_col,
                    factory=algo_cfg["factory"],
                    best_params=best_params,
                    uses_sample_weight=algo_cfg["uses_sample_weight"],
                )

                model_path = MODELS_DIR / f"stress_{config_name}.joblib"
                joblib.dump(
                    {
                        "pipeline": final_pipe,
                        "feature_columns": feat_cols,
                        "label_column": label_col,
                        "classes_": final_pipe.named_steps["clf"].classes_.tolist(),
                        "best_params": best_params,
                        "metrics": metrics,
                        "algo": algo_key,
                        "feature_scheme": feat_key,
                        "label_scheme": label_key,
                    },
                    model_path,
                )

                fitted_models[config_name] = {
                    "pipeline": final_pipe,
                    "feature_columns": feat_cols,
                    "label_column": label_col,
                }

                summary[config_name] = {
                    "algo": algo_key,
                    "label_scheme": label_key,
                    "label_column": label_col,
                    "feature_scheme": feat_key,
                    "n_features": len(feat_cols),
                    "metrics": {
                        k: v for k, v in metrics.items()
                        if k not in ("classification_report", "confusion_matrix")
                    },
                    "best_params": best_params,
                    "fold_records": cv_out["fold_records"],
                    "elapsed_s": float(time.time() - t0),
                    "model_path": str(model_path.relative_to(PROJECT_ROOT)),
                }
                
                  # Save incrementally after each config
                summary_path = REPORTS_DIR / "summary_partial.json"
                with summary_path.open("w") as fh:
                    json.dump(summary, fh, indent=2, default=_to_jsonable)

                m = metrics
                extras = ""
                if "mae" in m:
                    extras = f" mae={m['mae']:.3f} off1={m['off_by_one_accuracy']:.3f}"
                print(
                    f"  >> acc={m['accuracy']:.3f} bal_acc={m['balanced_accuracy']:.3f} "
                    f"f1_macro={m['f1_macro']:.3f} f1_weighted={m['f1_weighted']:.3f}{extras}"
                )

    print("\n=== feature importance ===")
    write_feature_importance(fitted_models, df)

    summary_path = REPORTS_DIR / "summary.json"
    with summary_path.open("w") as fh:
        json.dump(summary, fh, indent=2, default=_to_jsonable)
    print(f"\nSummary written to {summary_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    run_all()
