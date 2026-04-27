#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from stress_pipeline.exam_grades import build_exam_feature_table, load_exam_grades


MODEL_SPECS = [
    {
        "model_id": "quantile_classifier",
        "display_name": "Best quantile classifier",
        "path": Path("artifacts/eda_motion_cleaned_feature_selection_quantile/stress_model_quantile.joblib"),
        "target_mode": "classifier",
        "cv_family": "subject_grouped",
    },
    {
        "model_id": "fixed_classifier",
        "display_name": "Best fixed classifier",
        "path": Path("artifacts/scr_eda_feature_selection_fixed/stress_model_fixed.joblib"),
        "target_mode": "classifier",
        "cv_family": "subject_grouped",
    },
    {
        "model_id": "quantile_regressor",
        "display_name": "Best quantile regressor",
        "path": Path("artifacts/regression_first_quantile/stress_regression_model_quantile.joblib"),
        "target_mode": "regression",
        "cv_family": "subject_grouped",
    },
    {
        "model_id": "fixed_regressor",
        "display_name": "Best fixed regressor",
        "path": Path("artifacts/regression_first_fixed/stress_regression_model_fixed.joblib"),
        "target_mode": "regression",
        "cv_family": "subject_grouped",
    },
    {
        "model_id": "quantile_random_window_classifier",
        "display_name": "Best quantile random-window classifier",
        "path": Path("artifacts/random_window_cv_quantile/stress_model_quantile.joblib"),
        "target_mode": "classifier",
        "cv_family": "random_window_inflated",
    },
    {
        "model_id": "fixed_random_window_classifier",
        "display_name": "Best fixed random-window classifier",
        "path": Path("artifacts/random_window_cv_fixed/stress_model_fixed.joblib"),
        "target_mode": "classifier",
        "cv_family": "random_window_inflated",
    },
]

LABEL_ORDER = ["low", "medium", "high"]
LABEL_TO_ORDINAL = {"low": 1.0, "medium": 2.0, "high": 3.0}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply stress models to exam wearable data and correlate with grades.")
    parser.add_argument("--exam-root", type=Path, default=Path("exam-dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/exam_grade_stress_application"))
    parser.add_argument("--window-seconds", type=float, default=60.0)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--disable-eda-motion-cleaning", action="store_true")
    parser.add_argument("--eda-motion-subwindow-seconds", type=float, default=5.0)
    parser.add_argument("--eda-motion-cutoff-mad", type=float, default=1.5)
    parser.add_argument("--eda-min-clean-fraction", type=float, default=0.25)
    return parser.parse_args()


def _resolve_model_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def _classify_scores(scores: np.ndarray, binning: dict[str, Any]) -> pd.Series:
    edges = binning.get("edges") or []
    if len(edges) != 2:
        raise ValueError(f"Expected two bin edges for {binning!r}.")
    return pd.cut(
        pd.Series(np.asarray(scores, dtype=float)),
        bins=[-float("inf"), float(edges[0]), float(edges[1]), float("inf")],
        labels=LABEL_ORDER,
        right=True,
        include_lowest=True,
    ).astype(str)


def _load_models() -> list[dict[str, Any]]:
    loaded: list[dict[str, Any]] = []
    for spec in MODEL_SPECS:
        path = _resolve_model_path(spec["path"])
        if not path.exists():
            raise FileNotFoundError(f"Missing model bundle: {path}")
        bundle = joblib.load(path)
        loaded.append({**spec, "path": path, "bundle": bundle})
    return loaded


def _predict_windows(features: pd.DataFrame, models: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    prediction_frames: list[pd.DataFrame] = []
    model_metadata: list[dict[str, object]] = []
    base_columns = ["subject", "exam", "window_index", "window_start_seconds", "window_end_seconds", "session_path"]
    for spec in models:
        bundle = spec["bundle"]
        feature_columns = list(bundle["feature_columns"])
        missing = [column for column in feature_columns if column not in features.columns]
        if missing:
            raise ValueError(f"{spec['model_id']} is missing required feature columns: {missing}")

        predictions = bundle["model"].predict(features[feature_columns])
        frame = features[base_columns].copy()
        frame["model_id"] = spec["model_id"]
        frame["display_name"] = spec["display_name"]
        frame["target_mode"] = spec["target_mode"]
        frame["cv_family"] = spec["cv_family"]
        frame["bundle_cv_mode"] = bundle.get("cv_mode", "subject_grouped")
        frame["binning_mode"] = bundle.get("binning", {}).get("mode", "")
        if spec["target_mode"] == "regression":
            prediction_scores = np.asarray(predictions, dtype=float)
            prediction_classes = _classify_scores(prediction_scores, bundle["binning"])
            frame["predicted_stress_score"] = prediction_scores
            frame["predicted_stress_class"] = prediction_classes.to_numpy()
        else:
            frame["predicted_stress_score"] = np.nan
            frame["predicted_stress_class"] = pd.Series(predictions).astype(str).to_numpy()
        frame["predicted_stress_ordinal"] = frame["predicted_stress_class"].map(LABEL_TO_ORDINAL)
        prediction_frames.append(frame)
        model_metadata.append(
            {
                "model_id": spec["model_id"],
                "display_name": spec["display_name"],
                "target_mode": spec["target_mode"],
                "cv_family": spec["cv_family"],
                "bundle_cv_mode": bundle.get("cv_mode", "subject_grouped"),
                "binning": bundle.get("binning", {}),
                "feature_count": len(feature_columns),
                "bundle_path": str(spec["path"]),
            }
        )
    return pd.concat(prediction_frames, ignore_index=True), pd.DataFrame(model_metadata)


def _aggregate_predictions(window_predictions: pd.DataFrame, grades: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for keys, group in window_predictions.groupby(
        ["model_id", "display_name", "target_mode", "cv_family", "bundle_cv_mode", "binning_mode", "subject", "exam"],
        dropna=False,
    ):
        (
            model_id,
            display_name,
            target_mode,
            cv_family,
            bundle_cv_mode,
            binning_mode,
            subject,
            exam,
        ) = keys
        class_counts = group["predicted_stress_class"].value_counts(normalize=True)
        score_values = pd.to_numeric(group["predicted_stress_score"], errors="coerce")
        rows.append(
            {
                "model_id": model_id,
                "display_name": display_name,
                "target_mode": target_mode,
                "cv_family": cv_family,
                "bundle_cv_mode": bundle_cv_mode,
                "binning_mode": binning_mode,
                "subject": subject,
                "exam": exam,
                "n_windows": int(len(group)),
                "stress_ordinal_mean": float(group["predicted_stress_ordinal"].mean()),
                "stress_ordinal_median": float(group["predicted_stress_ordinal"].median()),
                "stress_low_fraction": float(class_counts.get("low", 0.0)),
                "stress_medium_fraction": float(class_counts.get("medium", 0.0)),
                "stress_high_fraction": float(class_counts.get("high", 0.0)),
                "predicted_score_mean": float(score_values.mean()) if score_values.notna().any() else np.nan,
                "predicted_score_median": float(score_values.median()) if score_values.notna().any() else np.nan,
                "predicted_score_std": float(score_values.std(ddof=0)) if score_values.notna().any() else np.nan,
            }
        )
    summary = pd.DataFrame(rows)
    return summary.merge(grades, on=["subject", "exam"], how="left", validate="many_to_one")


def _safe_correlation(x: pd.Series, y: pd.Series, method: str) -> tuple[float | None, float | None, int]:
    pairs = pd.DataFrame({"x": x, "y": y}).dropna()
    n = int(len(pairs))
    if n < 3 or pairs["x"].nunique() < 2 or pairs["y"].nunique() < 2:
        return None, None, n
    result = pearsonr(pairs["x"], pairs["y"]) if method == "pearson" else spearmanr(pairs["x"], pairs["y"])
    statistic = float(result.statistic) if np.isfinite(result.statistic) else None
    pvalue = float(result.pvalue) if np.isfinite(result.pvalue) else None
    return statistic, pvalue, n


def _correlations(exam_summary: pd.DataFrame) -> pd.DataFrame:
    metric_columns = [
        "stress_ordinal_mean",
        "stress_ordinal_median",
        "stress_low_fraction",
        "stress_medium_fraction",
        "stress_high_fraction",
        "predicted_score_mean",
        "predicted_score_median",
        "predicted_score_std",
    ]
    rows: list[dict[str, object]] = []
    scopes = [("overall", None)] + [(exam, exam) for exam in ["Midterm 1", "Midterm 2", "Final"]]
    for (model_id, display_name, target_mode, cv_family), model_group in exam_summary.groupby(
        ["model_id", "display_name", "target_mode", "cv_family"], dropna=False
    ):
        for scope, exam_name in scopes:
            scoped = model_group if exam_name is None else model_group[model_group["exam"].eq(exam_name)]
            for metric in metric_columns:
                if metric not in scoped:
                    continue
                for method in ["spearman", "pearson"]:
                    statistic, pvalue, n = _safe_correlation(scoped[metric], scoped["grade_percent"], method)
                    rows.append(
                        {
                            "model_id": model_id,
                            "display_name": display_name,
                            "target_mode": target_mode,
                            "cv_family": cv_family,
                            "scope": scope,
                            "stress_metric": metric,
                            "grade_metric": "grade_percent",
                            "method": method,
                            "n": n,
                            "correlation": statistic,
                            "p_value": pvalue,
                        }
                    )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    features, feature_report = build_exam_feature_table(
        args.exam_root,
        window_seconds=args.window_seconds,
        overlap=args.overlap,
        eda_motion_cleaning=not args.disable_eda_motion_cleaning,
        eda_motion_subwindow_seconds=args.eda_motion_subwindow_seconds,
        eda_motion_cutoff_mad=args.eda_motion_cutoff_mad,
        eda_min_clean_fraction=args.eda_min_clean_fraction,
    )
    if features.empty:
        raise SystemExit("No exam features were produced.")
    if any(column.startswith("grade") for column in features.columns):
        raise AssertionError("Grade columns leaked into the pre-prediction feature table.")

    grades = load_exam_grades(args.exam_root)
    models = _load_models()
    window_predictions, model_metadata = _predict_windows(features, models)
    exam_summary = _aggregate_predictions(window_predictions, grades)
    correlations = _correlations(exam_summary)

    features.to_csv(args.output_dir / "exam_stress_features.csv", index=False)
    feature_report.to_csv(args.output_dir / "exam_feature_quality_report.csv", index=False)
    model_metadata.to_csv(args.output_dir / "applied_model_metadata.csv", index=False)
    window_predictions.to_csv(args.output_dir / "window_stress_predictions.csv", index=False)
    exam_summary.to_csv(args.output_dir / "exam_stress_grade_summary.csv", index=False)
    correlations.to_csv(args.output_dir / "stress_grade_correlations.csv", index=False)
    with (args.output_dir / "stress_grade_correlations.json").open("w", encoding="utf-8") as fh:
        json.dump(correlations.to_dict(orient="records"), fh, indent=2)

    metadata = {
        "n_feature_rows": int(len(features)),
        "n_exam_sessions": int(features[["subject", "exam"]].drop_duplicates().shape[0]),
        "n_models": int(len(models)),
        "n_window_predictions": int(len(window_predictions)),
        "n_exam_model_summaries": int(len(exam_summary)),
        "feature_table_contains_grade_columns": bool(any(column.startswith("grade") for column in features.columns)),
    }
    with (args.output_dir / "run_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    print(
        f"exam_sessions={metadata['n_exam_sessions']} "
        f"feature_rows={metadata['n_feature_rows']} "
        f"models={metadata['n_models']} "
        f"exam_model_summaries={metadata['n_exam_model_summaries']}"
    )
    strongest = correlations.dropna(subset=["correlation"]).copy()
    if not strongest.empty:
        strongest["abs_correlation"] = strongest["correlation"].abs()
        row = strongest.sort_values("abs_correlation", ascending=False).iloc[0]
        print(
            "strongest_correlation="
            f"{row['model_id']} {row['scope']} {row['stress_metric']} "
            f"{row['method']} r={row['correlation']:.3f} p={row['p_value']:.3f} n={int(row['n'])}"
        )


if __name__ == "__main__":
    main()
