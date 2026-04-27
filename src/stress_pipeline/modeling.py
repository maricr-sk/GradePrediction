from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectPercentile, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
)
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from stress_pipeline.labels import StressQuantileBinner, fixed_stress_bins


LABEL_ORDER = ["low", "medium", "high"]
MOTION_FILTER_COLUMN = "acc_motion_energy"
METADATA_COLUMNS = {
    "subject",
    "protocol",
    "stage",
    "window_index",
    "window_start_seconds",
    "window_end_seconds",
    "stress_score",
    "stress_bin",
}


def feature_columns(features: pd.DataFrame) -> list[str]:
    return [column for column in features.columns if column not in METADATA_COLUMNS and pd.api.types.is_numeric_dtype(features[column])]


def _label_for_float(value: float) -> str:
    return str(value).replace(".", "p")


def _validate_feature_controls(selection_percentiles: list[int], pca_variances: list[float]) -> None:
    if any(percentile <= 0 or percentile > 100 for percentile in selection_percentiles):
        raise ValueError("--selection-percentiles values must be in the interval (0, 100].")
    if any(variance <= 0 or variance > 1 for variance in pca_variances):
        raise ValueError("--pca-variances values must be in the interval (0, 1].")


def _base_estimators(random_state: int) -> dict[str, object]:
    return {
        "logistic_regression": LogisticRegression(max_iter=2_000, class_weight="balanced", random_state=random_state),
        "svm_rbf": SVC(C=1.0, kernel="rbf", class_weight="balanced", random_state=random_state),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=random_state,
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=random_state),
    }


def _base_models(
    random_state: int,
    feature_mode: str = "none",
    selection_percentiles: list[int] | None = None,
    pca_variances: list[float] | None = None,
) -> dict[str, Pipeline]:
    selection_percentiles = selection_percentiles or [50, 75]
    pca_variances = pca_variances or [0.9, 0.95]
    _validate_feature_controls(selection_percentiles, pca_variances)

    estimators = _base_estimators(random_state)
    models: dict[str, Pipeline] = {
        "dummy": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "logistic_regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", estimators["logistic_regression"]),
            ]
        ),
        "svm_rbf": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", estimators["svm_rbf"]),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", estimators["random_forest"]),
            ]
        ),
        "gradient_boosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", estimators["gradient_boosting"]),
            ]
        ),
    }
    if feature_mode == "none":
        return models
    if feature_mode not in {"anova", "pca", "anova_pca", "all"}:
        raise ValueError(f"Unsupported feature mode: {feature_mode}")

    if feature_mode in {"anova", "all"}:
        for percentile in selection_percentiles:
            for model_name, estimator in estimators.items():
                steps = [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("select", SelectPercentile(score_func=f_classif, percentile=percentile)),
                ]
                if model_name in {"logistic_regression", "svm_rbf"}:
                    steps.append(("scaler", StandardScaler()))
                steps.append(("model", estimator))
                models[f"{model_name}_anova{percentile}"] = Pipeline(steps)

    if feature_mode in {"pca", "all"}:
        for variance in pca_variances:
            label = _label_for_float(variance)
            for model_name in ["logistic_regression", "svm_rbf"]:
                models[f"{model_name}_pca{label}"] = Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                        ("pca", PCA(n_components=variance, random_state=random_state)),
                        ("model", estimators[model_name]),
                    ]
                )

    if feature_mode in {"anova_pca", "all"}:
        for percentile in selection_percentiles:
            for variance in pca_variances:
                label = _label_for_float(variance)
                for model_name in ["logistic_regression", "svm_rbf"]:
                    models[f"{model_name}_anova{percentile}_pca{label}"] = Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            ("select", SelectPercentile(score_func=f_classif, percentile=percentile)),
                            ("scaler", StandardScaler()),
                            ("pca", PCA(n_components=variance, random_state=random_state)),
                            ("model", estimators[model_name]),
                        ]
                    )
    return models


def _base_regression_estimators(random_state: int) -> dict[str, object]:
    return {
        "random_forest_regressor": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=random_state,
        ),
        "gradient_boosting_regressor": GradientBoostingRegressor(random_state=random_state),
        "hist_gradient_boosting_regressor": HistGradientBoostingRegressor(random_state=random_state),
        "svr": SVR(C=1.0, kernel="rbf"),
    }


def _base_regression_models(
    random_state: int,
    feature_mode: str = "none",
    selection_percentiles: list[int] | None = None,
    pca_variances: list[float] | None = None,
) -> dict[str, Pipeline]:
    selection_percentiles = selection_percentiles or [50, 75]
    pca_variances = pca_variances or [0.9, 0.95]
    _validate_feature_controls(selection_percentiles, pca_variances)

    estimators = _base_regression_estimators(random_state)
    models: dict[str, Pipeline] = {
        "random_forest_regressor": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", estimators["random_forest_regressor"]),
            ]
        ),
        "gradient_boosting_regressor": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", estimators["gradient_boosting_regressor"]),
            ]
        ),
        "hist_gradient_boosting_regressor": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", estimators["hist_gradient_boosting_regressor"]),
            ]
        ),
        "svr": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", estimators["svr"]),
            ]
        ),
    }
    if feature_mode == "none":
        return models
    if feature_mode not in {"anova", "pca", "anova_pca", "all"}:
        raise ValueError(f"Unsupported feature mode: {feature_mode}")

    if feature_mode in {"anova", "all"}:
        for percentile in selection_percentiles:
            for model_name, estimator in estimators.items():
                steps = [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("select", SelectPercentile(score_func=f_regression, percentile=percentile)),
                ]
                if model_name == "svr":
                    steps.append(("scaler", StandardScaler()))
                steps.append(("model", estimator))
                models[f"{model_name}_anova{percentile}"] = Pipeline(steps)

    if feature_mode in {"pca", "all"}:
        for variance in pca_variances:
            label = _label_for_float(variance)
            models[f"svr_pca{label}"] = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("pca", PCA(n_components=variance, random_state=random_state)),
                    ("model", estimators["svr"]),
                ]
            )

    if feature_mode in {"anova_pca", "all"}:
        for percentile in selection_percentiles:
            for variance in pca_variances:
                label = _label_for_float(variance)
                models[f"svr_anova{percentile}_pca{label}"] = Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("select", SelectPercentile(score_func=f_regression, percentile=percentile)),
                        ("scaler", StandardScaler()),
                        ("pca", PCA(n_components=variance, random_state=random_state)),
                        ("model", estimators["svr"]),
                    ]
                )
    return models


def _maybe_add_smote(pipeline: Pipeline, use_smote: bool, y_train: pd.Series, random_state: int) -> Pipeline:
    if not use_smote:
        return pipeline
    min_class_count = y_train.value_counts().min()
    if min_class_count < 2:
        return pipeline
    try:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
    except ImportError:
        return pipeline

    steps = list(pipeline.steps)
    insert_at = 1
    if len(steps) > 1 and steps[1][0] == "scaler":
        insert_at = 2
    k_neighbors = max(1, min(5, int(min_class_count) - 1))
    steps.insert(insert_at, ("smote", SMOTE(k_neighbors=k_neighbors, random_state=random_state)))
    return ImbPipeline(steps)


def _splitter(
    features: pd.DataFrame,
    y_for_split: pd.Series,
    random_state: int,
    cv_mode: str = "subject_grouped",
):
    if cv_mode == "random_window":
        n_splits = min(5, len(features))
        min_class = y_for_split.value_counts().min()
        if n_splits >= 2 and min_class >= n_splits:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            return splitter.split(features, y_for_split)
        splitter = KFold(n_splits=max(2, n_splits), shuffle=True, random_state=random_state)
        return splitter.split(features)
    if cv_mode != "subject_grouped":
        raise ValueError("--cv-mode must be one of: subject_grouped, random_window.")

    groups = features["subject"].astype(str)
    n_groups = groups.nunique()
    n_splits = min(5, n_groups)
    min_class = y_for_split.value_counts().min()
    if n_splits >= 2 and min_class >= n_splits:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        return splitter.split(features, y_for_split, groups)
    splitter = GroupKFold(n_splits=max(2, n_splits))
    return splitter.split(features, y_for_split, groups)


def _fold_labels(train_scores: pd.Series, valid_scores: pd.Series, binning: str) -> tuple[pd.Series, pd.Series, dict[str, Any]]:
    if binning == "fixed":
        return fixed_stress_bins(train_scores), fixed_stress_bins(valid_scores), {"mode": "fixed", "edges": [3.0, 6.0]}
    if binning == "quantile":
        binner = StressQuantileBinner().fit(train_scores)
        return binner.transform(train_scores), binner.transform(valid_scores), {"mode": "quantile", "edges": list(binner.edges_ or [])}
    raise ValueError(f"Unsupported binning mode: {binning}")


def _motion_filtered_indices(
    features: pd.DataFrame,
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    max_motion_quantile: float | None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    info: dict[str, Any] = {
        "enabled": max_motion_quantile is not None,
        "column": MOTION_FILTER_COLUMN,
        "max_motion_quantile": max_motion_quantile,
        "train_rows_before": int(len(train_idx)),
        "valid_rows_before": int(len(valid_idx)),
        "train_rows_after": int(len(train_idx)),
        "valid_rows_after": int(len(valid_idx)),
        "cutoff": None,
    }
    if max_motion_quantile is None:
        return train_idx, valid_idx, info
    if not 0 < max_motion_quantile <= 1:
        raise ValueError("--max-motion-quantile must be in the interval (0, 1].")
    if MOTION_FILTER_COLUMN not in features:
        info["reason"] = f"{MOTION_FILTER_COLUMN} not available"
        return train_idx, valid_idx, info

    train_motion = pd.to_numeric(features.iloc[train_idx][MOTION_FILTER_COLUMN], errors="coerce")
    finite_train_motion = train_motion[np.isfinite(train_motion)]
    if finite_train_motion.empty:
        info["reason"] = "no finite training motion values"
        return train_idx, valid_idx, info

    cutoff = float(finite_train_motion.quantile(max_motion_quantile))
    valid_motion = pd.to_numeric(features.iloc[valid_idx][MOTION_FILTER_COLUMN], errors="coerce")
    train_keep = train_motion.isna() | (train_motion <= cutoff)
    valid_keep = valid_motion.isna() | (valid_motion <= cutoff)
    filtered_train_idx = train_idx[train_keep.to_numpy()]
    filtered_valid_idx = valid_idx[valid_keep.to_numpy()]
    info.update(
        {
            "train_rows_after": int(len(filtered_train_idx)),
            "valid_rows_after": int(len(filtered_valid_idx)),
            "train_rows_dropped": int(len(train_idx) - len(filtered_train_idx)),
            "valid_rows_dropped": int(len(valid_idx) - len(filtered_valid_idx)),
            "cutoff": cutoff,
        }
    )
    return filtered_train_idx, filtered_valid_idx, info


def _metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABEL_ORDER, average="macro", zero_division=0)),
        "classification_report": classification_report(y_true, y_pred, labels=LABEL_ORDER, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABEL_ORDER).tolist(),
    }


def _safe_spearman(y_true: pd.Series, y_pred: np.ndarray) -> float | None:
    true_values = pd.to_numeric(y_true, errors="coerce").to_numpy(dtype=float)
    pred_values = np.asarray(y_pred, dtype=float)
    finite = np.isfinite(true_values) & np.isfinite(pred_values)
    if finite.sum() < 2:
        return None
    if np.unique(true_values[finite]).size < 2 or np.unique(pred_values[finite]).size < 2:
        return None
    statistic = spearmanr(true_values[finite], pred_values[finite]).statistic
    return float(statistic) if np.isfinite(statistic) else None


def _regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, Any]:
    true_values = pd.to_numeric(y_true, errors="coerce").to_numpy(dtype=float)
    pred_values = np.asarray(y_pred, dtype=float)
    return {
        "mae": float(mean_absolute_error(true_values, pred_values)),
        "rmse": float(np.sqrt(mean_squared_error(true_values, pred_values))),
        "spearman": _safe_spearman(y_true, pred_values),
    }


def _bin_regression_predictions(
    train_scores: pd.Series,
    valid_scores: pd.Series,
    predictions: np.ndarray,
    binning: str,
) -> tuple[pd.Series, pd.Series, dict[str, Any]]:
    prediction_scores = pd.Series(np.asarray(predictions, dtype=float), index=valid_scores.index)
    if binning == "fixed":
        return (
            fixed_stress_bins(valid_scores),
            fixed_stress_bins(prediction_scores),
            {"mode": "fixed", "edges": [3.0, 6.0]},
        )
    if binning == "quantile":
        binner = StressQuantileBinner().fit(train_scores)
        return (
            binner.transform(valid_scores),
            binner.transform(prediction_scores),
            {"mode": "quantile", "edges": list(binner.edges_ or [])},
        )
    raise ValueError(f"Unsupported binning mode: {binning}")


def _mean_optional(values: list[float | None]) -> float | None:
    finite = [value for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(finite)) if finite else None


def _best_continuous_key(row: dict[str, Any]) -> tuple[float, float, float]:
    spearman = row["mean_spearman"]
    spearman_key = spearman if spearman is not None else -float("inf")
    return (float(spearman_key), -float(row["mean_rmse"]), -float(row["mean_mae"]))


def _best_binned_key(row: dict[str, Any]) -> tuple[float, float, float]:
    return (
        float(row["mean_binned_macro_f1"]),
        float(row["mean_binned_balanced_accuracy"]),
        -float(row["mean_rmse"]),
    )


def train_and_evaluate(
    features: pd.DataFrame,
    binning: str,
    output_dir: Path,
    use_smote: bool = False,
    max_motion_quantile: float | None = None,
    feature_mode: str = "none",
    selection_percentiles: list[int] | None = None,
    pca_variances: list[float] | None = None,
    feature_metadata: dict[str, Any] | None = None,
    cv_mode: str = "subject_grouped",
    random_state: int = 42,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cols = feature_columns(features)
    if not cols:
        raise ValueError("No numeric feature columns were produced.")

    x = features[cols]
    y_for_split = fixed_stress_bins(features["stress_score"])
    models = _base_models(
        random_state,
        feature_mode=feature_mode,
        selection_percentiles=selection_percentiles,
        pca_variances=pca_variances,
    )
    model_results: dict[str, list[dict[str, Any]]] = {name: [] for name in models}

    fold_filter_results: list[dict[str, Any]] = []
    for fold_idx, (train_idx, valid_idx) in enumerate(_splitter(features, y_for_split, random_state, cv_mode=cv_mode)):
        train_idx = np.asarray(train_idx)
        valid_idx = np.asarray(valid_idx)
        train_subjects = set(features.iloc[train_idx]["subject"])
        valid_subjects = set(features.iloc[valid_idx]["subject"])
        overlap = train_subjects & valid_subjects
        if cv_mode == "subject_grouped" and overlap:
            raise AssertionError(f"Subject leakage across fold {fold_idx}: {sorted(overlap)}")

        train_idx, valid_idx, motion_filter_info = _motion_filtered_indices(
            features, train_idx, valid_idx, max_motion_quantile
        )
        motion_filter_info["fold"] = fold_idx
        fold_filter_results.append(motion_filter_info)
        if len(train_idx) == 0 or len(valid_idx) == 0:
            continue

        y_train, y_valid, bin_info = _fold_labels(
            features.iloc[train_idx]["stress_score"],
            features.iloc[valid_idx]["stress_score"],
            binning,
        )
        for model_name, base_model in models.items():
            if y_train.nunique() < 2:
                continue
            model = _maybe_add_smote(deepcopy(base_model), use_smote, y_train, random_state)
            model.fit(x.iloc[train_idx], y_train)
            predictions = model.predict(x.iloc[valid_idx])
            result = _metrics(y_valid, predictions)
            result.update(
                {
                    "fold": fold_idx,
                    "model": model_name,
                    "binning": bin_info,
                    "train_subjects": sorted(train_subjects),
                    "valid_subjects": sorted(valid_subjects),
                    "subject_overlap_count": int(len(overlap)),
                    "train_class_counts": y_train.value_counts().to_dict(),
                    "valid_class_counts": y_valid.value_counts().to_dict(),
                    "motion_filter": motion_filter_info,
                    "cv_mode": cv_mode,
                }
            )
            model_results[model_name].append(result)

    summary = []
    for model_name, fold_results in model_results.items():
        if not fold_results:
            continue
        summary.append(
            {
                "model": model_name,
                "folds": len(fold_results),
                "mean_macro_f1": float(np.mean([fold["macro_f1"] for fold in fold_results])),
                "mean_balanced_accuracy": float(np.mean([fold["balanced_accuracy"] for fold in fold_results])),
                "mean_accuracy": float(np.mean([fold["accuracy"] for fold in fold_results])),
            }
        )
    if not summary:
        raise ValueError("No model could be trained with the available labels.")
    best = max(summary, key=lambda row: (row["mean_macro_f1"], row["mean_balanced_accuracy"]))

    final_idx = np.arange(len(features))
    final_idx, _, final_motion_filter = _motion_filtered_indices(
        features, final_idx, np.array([], dtype=int), max_motion_quantile
    )
    if len(final_idx) == 0:
        raise ValueError("Motion filtering removed all rows from final training.")

    full_scores = features.iloc[final_idx]["stress_score"]
    if binning == "fixed":
        full_y = fixed_stress_bins(full_scores)
        final_bin_info = {"mode": "fixed", "edges": [3.0, 6.0]}
    else:
        full_binner = StressQuantileBinner().fit(full_scores)
        full_y = full_binner.transform(full_scores)
        final_bin_info = {"mode": "quantile", "edges": list(full_binner.edges_ or [])}

    final_model = deepcopy(models[best["model"]])
    final_model = _maybe_add_smote(final_model, use_smote, full_y, random_state)
    final_model.fit(x.iloc[final_idx], full_y)

    bundle = {
        "model": final_model,
        "feature_columns": cols,
        "binning": final_bin_info,
        "label_order": LABEL_ORDER,
        "motion_filter": final_motion_filter,
        "feature_metadata": feature_metadata or {},
        "feature_mode": feature_mode,
        "cv_mode": cv_mode,
    }
    joblib.dump(bundle, output_dir / f"stress_model_{binning}.joblib")

    metrics = {
        "binning": binning,
        "use_smote": use_smote,
        "max_motion_quantile": max_motion_quantile,
        "feature_mode": feature_mode,
        "cv_mode": cv_mode,
        "selection_percentiles": selection_percentiles or [50, 75],
        "pca_variances": pca_variances or [0.9, 0.95],
        "motion_filter_column": MOTION_FILTER_COLUMN,
        "feature_metadata": feature_metadata or {},
        "feature_columns": cols,
        "n_rows": int(len(features)),
        "n_subjects": int(features["subject"].nunique()),
        "overall_class_counts": full_y.value_counts().to_dict(),
        "best_model": best,
        "model_summary": summary,
        "fold_filter_results": fold_filter_results,
        "final_motion_filter": final_motion_filter,
        "fold_results": [fold for folds in model_results.values() for fold in folds],
        "final_binning": final_bin_info,
    }
    with (output_dir / f"stress_metrics_{binning}.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    return metrics


def train_regressors_and_evaluate(
    features: pd.DataFrame,
    binning: str,
    output_dir: Path,
    max_motion_quantile: float | None = None,
    feature_mode: str = "none",
    selection_percentiles: list[int] | None = None,
    pca_variances: list[float] | None = None,
    feature_metadata: dict[str, Any] | None = None,
    cv_mode: str = "subject_grouped",
    random_state: int = 42,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cols = feature_columns(features)
    if not cols:
        raise ValueError("No numeric feature columns were produced.")

    x = features[cols]
    y_for_split = fixed_stress_bins(features["stress_score"])
    models = _base_regression_models(
        random_state,
        feature_mode=feature_mode,
        selection_percentiles=selection_percentiles,
        pca_variances=pca_variances,
    )
    model_results: dict[str, list[dict[str, Any]]] = {name: [] for name in models}

    fold_filter_results: list[dict[str, Any]] = []
    for fold_idx, (train_idx, valid_idx) in enumerate(_splitter(features, y_for_split, random_state, cv_mode=cv_mode)):
        train_idx = np.asarray(train_idx)
        valid_idx = np.asarray(valid_idx)
        train_subjects = set(features.iloc[train_idx]["subject"])
        valid_subjects = set(features.iloc[valid_idx]["subject"])
        overlap = train_subjects & valid_subjects
        if cv_mode == "subject_grouped" and overlap:
            raise AssertionError(f"Subject leakage across fold {fold_idx}: {sorted(overlap)}")

        train_idx, valid_idx, motion_filter_info = _motion_filtered_indices(
            features, train_idx, valid_idx, max_motion_quantile
        )
        motion_filter_info["fold"] = fold_idx
        fold_filter_results.append(motion_filter_info)
        if len(train_idx) == 0 or len(valid_idx) == 0:
            continue

        y_train_scores = pd.to_numeric(features.iloc[train_idx]["stress_score"], errors="coerce")
        y_valid_scores = pd.to_numeric(features.iloc[valid_idx]["stress_score"], errors="coerce")
        for model_name, base_model in models.items():
            model = deepcopy(base_model)
            model.fit(x.iloc[train_idx], y_train_scores)
            predictions = model.predict(x.iloc[valid_idx])
            regression_result = _regression_metrics(y_valid_scores, predictions)
            y_valid_bins, prediction_bins, bin_info = _bin_regression_predictions(
                y_train_scores,
                y_valid_scores,
                predictions,
                binning,
            )
            binned_result = _metrics(y_valid_bins, prediction_bins.to_numpy())
            result = {
                **regression_result,
                "binned_accuracy": binned_result["accuracy"],
                "binned_balanced_accuracy": binned_result["balanced_accuracy"],
                "binned_macro_f1": binned_result["macro_f1"],
                "binned_classification_report": binned_result["classification_report"],
                "binned_confusion_matrix": binned_result["confusion_matrix"],
                "fold": fold_idx,
                "model": model_name,
                "binning": bin_info,
                "train_subjects": sorted(train_subjects),
                "valid_subjects": sorted(valid_subjects),
                "subject_overlap_count": int(len(overlap)),
                "train_score_mean": float(y_train_scores.mean()),
                "valid_score_mean": float(y_valid_scores.mean()),
                "prediction_mean": float(np.mean(predictions)),
                "prediction_min": float(np.min(predictions)),
                "prediction_max": float(np.max(predictions)),
                "valid_class_counts": y_valid_bins.value_counts().to_dict(),
                "predicted_class_counts": prediction_bins.value_counts().to_dict(),
                "motion_filter": motion_filter_info,
                "cv_mode": cv_mode,
            }
            model_results[model_name].append(result)

    summary = []
    for model_name, fold_results in model_results.items():
        if not fold_results:
            continue
        summary.append(
            {
                "model": model_name,
                "folds": len(fold_results),
                "mean_mae": float(np.mean([fold["mae"] for fold in fold_results])),
                "mean_rmse": float(np.mean([fold["rmse"] for fold in fold_results])),
                "mean_spearman": _mean_optional([fold["spearman"] for fold in fold_results]),
                "mean_binned_macro_f1": float(np.mean([fold["binned_macro_f1"] for fold in fold_results])),
                "mean_binned_balanced_accuracy": float(
                    np.mean([fold["binned_balanced_accuracy"] for fold in fold_results])
                ),
                "mean_binned_accuracy": float(np.mean([fold["binned_accuracy"] for fold in fold_results])),
            }
        )
    if not summary:
        raise ValueError("No regressor could be trained with the available scores.")

    best_continuous = max(summary, key=_best_continuous_key)
    best_binned = max(summary, key=_best_binned_key)

    final_idx = np.arange(len(features))
    final_idx, _, final_motion_filter = _motion_filtered_indices(
        features, final_idx, np.array([], dtype=int), max_motion_quantile
    )
    if len(final_idx) == 0:
        raise ValueError("Motion filtering removed all rows from final regression training.")

    full_scores = pd.to_numeric(features.iloc[final_idx]["stress_score"], errors="coerce")
    if binning == "fixed":
        full_y_bins = fixed_stress_bins(full_scores)
        final_bin_info = {"mode": "fixed", "edges": [3.0, 6.0]}
    elif binning == "quantile":
        full_binner = StressQuantileBinner().fit(full_scores)
        full_y_bins = full_binner.transform(full_scores)
        final_bin_info = {"mode": "quantile", "edges": list(full_binner.edges_ or [])}
    else:
        raise ValueError(f"Unsupported binning mode: {binning}")

    final_model = deepcopy(models[best_binned["model"]])
    final_model.fit(x.iloc[final_idx], full_scores)

    bundle = {
        "model": final_model,
        "feature_columns": cols,
        "target_mode": "regression",
        "best_model_selection": "post_binned_macro_f1",
        "binning": final_bin_info,
        "label_order": LABEL_ORDER,
        "motion_filter": final_motion_filter,
        "feature_metadata": feature_metadata or {},
        "feature_mode": feature_mode,
        "cv_mode": cv_mode,
    }
    joblib.dump(bundle, output_dir / f"stress_regression_model_{binning}.joblib")

    metrics = {
        "target_mode": "regression",
        "binning": binning,
        "max_motion_quantile": max_motion_quantile,
        "feature_mode": feature_mode,
        "cv_mode": cv_mode,
        "selection_percentiles": selection_percentiles or [50, 75],
        "pca_variances": pca_variances or [0.9, 0.95],
        "motion_filter_column": MOTION_FILTER_COLUMN,
        "feature_metadata": feature_metadata or {},
        "feature_columns": cols,
        "n_rows": int(len(features)),
        "n_subjects": int(features["subject"].nunique()),
        "overall_class_counts": full_y_bins.value_counts().to_dict(),
        "best_continuous_model": best_continuous,
        "best_binned_model": best_binned,
        "best_model": best_binned,
        "model_summary": summary,
        "fold_filter_results": fold_filter_results,
        "final_motion_filter": final_motion_filter,
        "fold_results": [fold for folds in model_results.values() for fold in folds],
        "final_binning": final_bin_info,
    }
    with (output_dir / f"stress_regression_metrics_{binning}.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    return metrics
