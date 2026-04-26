from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from stress_pipeline.io import Signal
from stress_pipeline.segments import LabeledSegment, build_labeled_segments


BASELINE_NORMALIZED_COLUMNS = [
    "eda_mean",
    "hr_mean",
    "ibi_rmssd",
    "temp_mean",
    "acc_motion_energy",
]


def _fill_missing(values: np.ndarray) -> np.ndarray:
    values = values.astype(float)
    if values.size == 0:
        return values
    if np.all(np.isnan(values)):
        return values
    mean_value = np.nanmean(values)
    return np.where(np.isnan(values), mean_value, values)


def _safe_filter(values: np.ndarray, sampling_rate: float | None, cutoff: float, kind: str, order: int = 3) -> np.ndarray:
    values = _fill_missing(values)
    if values.size < max(12, order * 4) or sampling_rate is None or sampling_rate <= 0:
        return values
    nyquist = sampling_rate / 2.0
    normalized = cutoff / nyquist
    if normalized >= 1.0:
        normalized = 0.99
    if normalized <= 0:
        return values
    try:
        b, a = signal.butter(order, normalized, btype=kind)
        return signal.filtfilt(b, a, values)
    except ValueError:
        return values


def _signal_values_for_window(signal_data: Signal, start_seconds: float, end_seconds: float) -> pd.DataFrame:
    if signal_data.values.empty:
        return signal_data.values
    if signal_data.name == "IBI":
        mask = (signal_data.time_seconds >= start_seconds) & (signal_data.time_seconds < end_seconds)
    else:
        mask = (signal_data.time_seconds >= start_seconds) & (signal_data.time_seconds < end_seconds)
    return signal_data.values.loc[mask].reset_index(drop=True)


def _series_stats(prefix: str, values: np.ndarray) -> dict[str, float]:
    values = _fill_missing(values)
    if values.size == 0 or np.all(np.isnan(values)):
        return {
            f"{prefix}_mean": np.nan,
            f"{prefix}_std": np.nan,
            f"{prefix}_min": np.nan,
            f"{prefix}_max": np.nan,
        }
    return {
        f"{prefix}_mean": float(np.nanmean(values)),
        f"{prefix}_std": float(np.nanstd(values)),
        f"{prefix}_min": float(np.nanmin(values)),
        f"{prefix}_max": float(np.nanmax(values)),
    }


def _ibi_hrv_features(values: np.ndarray) -> dict[str, float]:
    values = values.astype(float)
    valid = values[np.isfinite(values) & (values > 0)]
    if valid.size == 0:
        return {
            "ibi_sdnn": np.nan,
            "ibi_rmssd": np.nan,
            "ibi_pnn50": np.nan,
            "ibi_median": np.nan,
            "ibi_range": np.nan,
            "ibi_successive_diff_mean": np.nan,
            "ibi_successive_diff_std": np.nan,
        }

    successive_diff = np.diff(valid)
    return {
        "ibi_sdnn": float(np.std(valid, ddof=1)) if valid.size > 1 else np.nan,
        "ibi_rmssd": float(np.sqrt(np.mean(successive_diff**2))) if successive_diff.size else np.nan,
        "ibi_pnn50": float(np.mean(np.abs(successive_diff) > 0.05)) if successive_diff.size else np.nan,
        "ibi_median": float(np.median(valid)),
        "ibi_range": float(np.max(valid) - np.min(valid)),
        "ibi_successive_diff_mean": float(np.mean(successive_diff)) if successive_diff.size else np.nan,
        "ibi_successive_diff_std": float(np.std(successive_diff, ddof=1)) if successive_diff.size > 1 else np.nan,
    }


def _motion_quality_features(values: np.ndarray) -> dict[str, float]:
    values = _fill_missing(values)
    if values.size == 0 or np.all(np.isnan(values)):
        return {
            "acc_motion_intensity_mean": np.nan,
            "acc_motion_intensity_std": np.nan,
            "acc_motion_intensity_max": np.nan,
            "acc_motion_energy": np.nan,
            "acc_motion_quality_score": np.nan,
        }

    energy = float(np.nanmean(values**2))
    return {
        "acc_motion_intensity_mean": float(np.nanmean(values)),
        "acc_motion_intensity_std": float(np.nanstd(values)),
        "acc_motion_intensity_max": float(np.nanmax(values)),
        "acc_motion_energy": energy,
        "acc_motion_quality_score": float(1.0 / (1.0 + energy)),
    }


def _trendline_features(values: np.ndarray, sampling_rate: float | None, prefix: str = "eda_trend") -> dict[str, float]:
    values = _fill_missing(values)
    if values.size == 0 or np.all(np.isnan(values)):
        return {
            f"{prefix}_start_mean": np.nan,
            f"{prefix}_mid_mean": np.nan,
            f"{prefix}_end_mean": np.nan,
            f"{prefix}_start_var": np.nan,
            f"{prefix}_mid_var": np.nan,
            f"{prefix}_end_var": np.nan,
            f"{prefix}_ratio_mid_over_edges": np.nan,
            f"{prefix}_diff_mean": np.nan,
            f"{prefix}_diff_var": np.nan,
        }
    trend = _safe_filter(values, sampling_rate, cutoff=0.01, kind="low")
    thirds = np.array_split(trend, 3)
    means = [np.nanmean(part) if part.size else np.nan for part in thirds]
    variances = [np.nanvar(part) if part.size else np.nan for part in thirds]
    denominator = means[0] + means[2]
    diff = np.diff(trend)
    return {
        f"{prefix}_start_mean": float(means[0]),
        f"{prefix}_mid_mean": float(means[1]),
        f"{prefix}_end_mean": float(means[2]),
        f"{prefix}_start_var": float(variances[0]),
        f"{prefix}_mid_var": float(variances[1]),
        f"{prefix}_end_var": float(variances[2]),
        f"{prefix}_ratio_mid_over_edges": float(means[1] / denominator) if denominator else np.nan,
        f"{prefix}_diff_mean": float(np.nanmean(diff)) if diff.size else np.nan,
        f"{prefix}_diff_var": float(np.nanvar(diff)) if diff.size else np.nan,
    }


def _features_for_signal(signal_data: Signal, start_seconds: float, end_seconds: float) -> dict[str, float]:
    window = _signal_values_for_window(signal_data, start_seconds, end_seconds)
    features: dict[str, float] = {}
    if signal_data.name == "ACC":
        filtered_axes: list[np.ndarray] = []
        for column in ["acc_x", "acc_y", "acc_z"]:
            if column in window:
                values = _safe_filter(window[column].to_numpy(dtype=float), signal_data.sampling_rate, 0.5, "high")
                filtered_axes.append(values)
                features.update(_series_stats(column, values))
        if {"acc_x", "acc_y", "acc_z"}.issubset(window.columns):
            magnitude = np.sqrt((window[["acc_x", "acc_y", "acc_z"]].to_numpy(dtype=float) ** 2).sum(axis=1))
            magnitude = _safe_filter(magnitude, signal_data.sampling_rate, 0.5, "high")
            features.update(_series_stats("acc_magnitude", magnitude))
        if len(filtered_axes) == 3:
            motion_intensity = np.sqrt((np.vstack(filtered_axes).T**2).sum(axis=1))
            features.update(_motion_quality_features(motion_intensity))
        return features

    if signal_data.name == "IBI":
        if "ibi_duration" in window:
            values = window["ibi_duration"].to_numpy(dtype=float)
            features.update(_series_stats("ibi", values))
            features.update(_ibi_hrv_features(values))
        return features

    column = window.columns[0] if not window.empty else None
    values = window[column].to_numpy(dtype=float) if column else np.array([])
    if signal_data.name == "EDA":
        values = _safe_filter(values, signal_data.sampling_rate, 1.9, "low")
        features.update(_series_stats("eda", values))
        features.update(_trendline_features(values, signal_data.sampling_rate))
    elif signal_data.name == "BVP":
        features.update(_series_stats("bvp", _safe_filter(values, signal_data.sampling_rate, 0.5, "high")))
    elif signal_data.name == "HR":
        features.update(_series_stats("hr", values))
    elif signal_data.name == "TEMP":
        features.update(_series_stats("temp", values))
    return features


def _single_column_segment_trend(
    segment: LabeledSegment,
    signal_name: str,
    column_name: str,
    feature_prefix: str,
    highpass_cutoff: float | None = None,
    lowpass_cutoff: float | None = None,
    absolute_values: bool = False,
) -> dict[str, float]:
    if signal_name in segment.dropped_signals:
        return {}
    signal_data = segment.session.signals.get(signal_name)
    if signal_data is None:
        return {}
    window = _signal_values_for_window(signal_data, segment.start_seconds, segment.end_seconds)
    column = column_name if column_name in window else None
    values = window[column].to_numpy(dtype=float) if column else np.array([])
    if highpass_cutoff is not None:
        values = _safe_filter(values, signal_data.sampling_rate, highpass_cutoff, "high")
    if lowpass_cutoff is not None:
        values = _safe_filter(values, signal_data.sampling_rate, lowpass_cutoff, "low")
    if absolute_values:
        values = np.abs(values)
    return _trendline_features(values, signal_data.sampling_rate, prefix=feature_prefix)


def _acc_movement_segment_trend(segment: LabeledSegment) -> dict[str, float]:
    if "ACC" in segment.dropped_signals:
        return {}
    acc_signal = segment.session.signals.get("ACC")
    if acc_signal is None:
        return {}
    window = _signal_values_for_window(acc_signal, segment.start_seconds, segment.end_seconds)
    if not {"acc_x", "acc_y", "acc_z"}.issubset(window.columns):
        return {}
    axes = [
        _safe_filter(window[column].to_numpy(dtype=float), acc_signal.sampling_rate, 0.5, "high")
        for column in ["acc_x", "acc_y", "acc_z"]
    ]
    movement = np.sqrt((np.vstack(axes).T**2).sum(axis=1))
    return _trendline_features(movement, acc_signal.sampling_rate, prefix="acc_movement_paper_trend")


def _paper_trend_features_for_segment(segment: LabeledSegment) -> dict[str, float]:
    features: dict[str, float] = {}
    features.update(
        _single_column_segment_trend(
            segment,
            signal_name="EDA",
            column_name="eda",
            feature_prefix="eda_paper_trend",
            lowpass_cutoff=1.9,
        )
    )
    features.update(
        _single_column_segment_trend(segment, signal_name="HR", column_name="hr", feature_prefix="hr_paper_trend")
    )
    features.update(
        _single_column_segment_trend(segment, signal_name="TEMP", column_name="temp", feature_prefix="temp_paper_trend")
    )
    features.update(
        _single_column_segment_trend(segment, signal_name="IBI", column_name="ibi_duration", feature_prefix="ibi_paper_trend")
    )
    features.update(
        _single_column_segment_trend(
            segment,
            signal_name="BVP",
            column_name="bvp",
            feature_prefix="bvp_amplitude_paper_trend",
            highpass_cutoff=0.5,
            absolute_values=True,
        )
    )
    features.update(_acc_movement_segment_trend(segment))
    return features


def _window_bounds(start_seconds: float, end_seconds: float, window_seconds: float, overlap: float) -> list[tuple[float, float]]:
    duration = end_seconds - start_seconds
    if duration <= 0:
        return []
    if duration <= window_seconds:
        return [(start_seconds, end_seconds)]
    step = window_seconds * (1.0 - overlap)
    bounds: list[tuple[float, float]] = []
    current = start_seconds
    while current + window_seconds <= end_seconds:
        bounds.append((current, current + window_seconds))
        current += step
    if bounds and bounds[-1][1] < end_seconds:
        bounds.append((end_seconds - window_seconds, end_seconds))
    return bounds


def features_for_segment(segment: LabeledSegment, window_seconds: float, overlap: float) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rows: list[dict[str, object]] = []
    report_rows: list[dict[str, object]] = []
    paper_trend_features = _paper_trend_features_for_segment(segment)
    for window_index, (start_seconds, end_seconds) in enumerate(
        _window_bounds(segment.start_seconds, segment.end_seconds, window_seconds, overlap)
    ):
        row: dict[str, object] = {
            "subject": segment.subject,
            "protocol": segment.protocol,
            "stage": segment.stage,
            "window_index": window_index,
            "window_start_seconds": start_seconds,
            "window_end_seconds": end_seconds,
            "stress_score": segment.stress_score,
        }
        row.update(paper_trend_features)
        for signal_name, signal_data in segment.session.signals.items():
            if signal_name in segment.dropped_signals:
                report_rows.append(
                    {
                        "subject": segment.subject,
                        "stage": segment.stage,
                        "window_start": start_seconds,
                        "action": "drop_signal_features",
                        "reason": f"{signal_name} marked unreliable by data_constraints.txt",
                    }
                )
                continue
            row.update(_features_for_signal(signal_data, start_seconds, end_seconds))
        rows.append(row)
    if not rows:
        report_rows.append(
            {
                "subject": segment.subject,
                "stage": segment.stage,
                "window_start": "",
                "action": "drop_stage",
                "reason": "no valid feature windows",
            }
        )
    return rows, report_rows


def _add_baseline_normalized_features(features: pd.DataFrame) -> pd.DataFrame:
    if features.empty or "subject" not in features or "stage" not in features:
        return features

    baseline_rows = features["stage"].astype(str).eq("Baseline")
    if not baseline_rows.any():
        return features

    available_columns = [column for column in BASELINE_NORMALIZED_COLUMNS if column in features]
    if not available_columns:
        return features

    baseline_values = features.loc[baseline_rows].groupby("subject")[available_columns].mean(numeric_only=True)
    normalized = features.copy()
    subjects = normalized["subject"]
    for column in available_columns:
        subject_baseline = subjects.map(baseline_values[column])
        normalized[f"{column}_delta_from_baseline"] = normalized[column] - subject_baseline
        valid_baseline = subject_baseline.abs() > 1e-12
        normalized[f"{column}_ratio_to_baseline"] = np.where(valid_baseline, normalized[column] / subject_baseline, np.nan)
    return normalized


def build_feature_table(
    wearable_root: Path,
    window_seconds: float = 60.0,
    overlap: float = 0.5,
    full_signal_model: bool = True,
    baseline_normalize: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    segments, report_rows = build_labeled_segments(wearable_root, full_signal_model=full_signal_model)
    feature_rows: list[dict[str, object]] = []
    for segment in segments:
        rows, segment_report = features_for_segment(segment, window_seconds, overlap)
        feature_rows.extend(rows)
        report_rows.extend(segment_report)
    features = pd.DataFrame(feature_rows)
    if baseline_normalize:
        features = _add_baseline_normalized_features(features)
    report = pd.DataFrame(report_rows)
    return features, report
