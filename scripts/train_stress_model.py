#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from stress_pipeline.constraints import build_quality_report_rows
from stress_pipeline.features import build_feature_table
from stress_pipeline.labels import apply_binning
from stress_pipeline.modeling import train_and_evaluate, train_regressors_and_evaluate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a stress model from wearable physiological features.")
    parser.add_argument("--wearable-root", type=Path, default=Path("wearable-data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--target-mode",
        choices=["classifier", "regression"],
        default="classifier",
        help="Train direct stress-bin classifiers or predict numeric stress scores before optional binning.",
    )
    parser.add_argument(
        "--cv-mode",
        choices=["subject_grouped", "random_window"],
        default="subject_grouped",
        help="Use subject-grouped CV or paper-style random window-level CV.",
    )
    parser.add_argument("--binning", choices=["fixed", "quantile"], default="fixed")
    parser.add_argument("--window-seconds", type=float, default=60.0)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--use-smote", action="store_true")
    parser.add_argument(
        "--max-motion-quantile",
        type=float,
        default=None,
        help="Drop windows above this training-fold quantile of ACC motion energy, e.g. 0.95.",
    )
    parser.add_argument(
        "--feature-mode",
        choices=["none", "anova", "pca", "anova_pca", "all"],
        default="none",
        help="Fit ANOVA feature selection and/or PCA inside each CV fold.",
    )
    parser.add_argument("--selection-percentiles", type=int, nargs="+", default=[50, 75])
    parser.add_argument("--pca-variances", type=float, nargs="+", default=[0.9, 0.95])
    parser.add_argument(
        "--baseline-normalize",
        action="store_true",
        help="Add per-subject delta/ratio features relative to that subject's Baseline windows.",
    )
    parser.add_argument(
        "--disable-eda-motion-cleaning",
        action="store_true",
        help="Disable ACC-informed EDA artifact handling.",
    )
    parser.add_argument(
        "--eda-motion-subwindow-seconds",
        type=float,
        default=5.0,
        help="Seconds per ACC subwindow used to decide which EDA samples are low-motion.",
    )
    parser.add_argument(
        "--eda-motion-cutoff-mad",
        type=float,
        default=1.5,
        help="Adaptive cutoff in scaled MADs above median ACC motion energy for EDA cleaning.",
    )
    parser.add_argument(
        "--eda-min-clean-fraction",
        type=float,
        default=0.25,
        help="Minimum fraction of low-motion subwindows required before emitting EDA features.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    features, feature_report = build_feature_table(
        args.wearable_root,
        window_seconds=args.window_seconds,
        overlap=args.overlap,
        full_signal_model=True,
        baseline_normalize=args.baseline_normalize,
        eda_motion_cleaning=not args.disable_eda_motion_cleaning,
        eda_motion_subwindow_seconds=args.eda_motion_subwindow_seconds,
        eda_motion_cutoff_mad=args.eda_motion_cutoff_mad,
        eda_min_clean_fraction=args.eda_min_clean_fraction,
    )
    if features.empty:
        raise SystemExit("No features were produced. Check input paths and tag mappings.")

    features["stress_bin"] = apply_binning(features["stress_score"], args.binning)
    features.to_csv(args.output_dir / "stress_features.csv", index=False)

    base_report = pd.DataFrame(build_quality_report_rows(args.wearable_root / "Wearable_Dataset" / "STRESS"))
    report = pd.concat([base_report, feature_report], ignore_index=True)
    report.to_csv(args.output_dir / "stress_quality_report.csv", index=False)

    feature_metadata = {
        "baseline_normalize": args.baseline_normalize,
        "eda_motion_cleaning": not args.disable_eda_motion_cleaning,
        "eda_motion_subwindow_seconds": args.eda_motion_subwindow_seconds,
        "eda_motion_cutoff_mad": args.eda_motion_cutoff_mad,
        "eda_min_clean_fraction": args.eda_min_clean_fraction,
    }
    if args.target_mode == "classifier":
        metrics = train_and_evaluate(
            features,
            binning=args.binning,
            output_dir=args.output_dir,
            use_smote=args.use_smote,
            max_motion_quantile=args.max_motion_quantile,
            feature_mode=args.feature_mode,
            selection_percentiles=args.selection_percentiles,
            pca_variances=args.pca_variances,
            feature_metadata=feature_metadata,
            cv_mode=args.cv_mode,
            random_state=args.random_state,
        )
        best = metrics["best_model"]
        print(
            f"best_model={best['model']} "
            f"mean_macro_f1={best['mean_macro_f1']:.3f} "
            f"mean_balanced_accuracy={best['mean_balanced_accuracy']:.3f}"
        )
    else:
        metrics = train_regressors_and_evaluate(
            features,
            binning=args.binning,
            output_dir=args.output_dir,
            max_motion_quantile=args.max_motion_quantile,
            feature_mode=args.feature_mode,
            selection_percentiles=args.selection_percentiles,
            pca_variances=args.pca_variances,
            feature_metadata=feature_metadata,
            cv_mode=args.cv_mode,
            random_state=args.random_state,
        )
        continuous = metrics["best_continuous_model"]
        binned = metrics["best_binned_model"]
        spearman = continuous["mean_spearman"]
        spearman_text = "nan" if spearman is None else f"{spearman:.3f}"
        print(
            f"best_continuous_model={continuous['model']} "
            f"mean_mae={continuous['mean_mae']:.3f} "
            f"mean_rmse={continuous['mean_rmse']:.3f} "
            f"mean_spearman={spearman_text}"
        )
        print(
            f"best_binned_model={binned['model']} "
            f"mean_macro_f1={binned['mean_binned_macro_f1']:.3f} "
            f"mean_balanced_accuracy={binned['mean_binned_balanced_accuracy']:.3f}"
        )
    print(f"rows={metrics['n_rows']} subjects={metrics['n_subjects']} binning={args.binning}")


if __name__ == "__main__":
    main()
