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

EDA_MOTION_SUBWINDOW_SECONDS = 5.0
EDA_MOTION_CUTOFF_MAD = 1.5
EDA_MIN_CLEAN_FRACTION = 0.25
EDA_TONIC_CUTOFF_HZ = 0.05
EDA_MIN_PEAK_PROMINENCE = 0.01
EDA_RISE_LOOKBACK_SECONDS = 10.0
EDA_NUMERIC_ZERO = 1e-9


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


def _signal_values_and_times_for_window(
    signal_data: Signal, start_seconds: float, end_seconds: float
) -> tuple[pd.DataFrame, np.ndarray]:
    if signal_data.values.empty:
        return signal_data.values, np.array([])
    if signal_data.name == "IBI":
        mask = (signal_data.time_seconds >= start_seconds) & (signal_data.time_seconds < end_seconds)
    else:
        mask = (signal_data.time_seconds >= start_seconds) & (signal_data.time_seconds < end_seconds)
    return signal_data.values.loc[mask].reset_index(drop=True), signal_data.time_seconds[mask]


def _signal_values_for_window(signal_data: Signal, start_seconds: float, end_seconds: float) -> pd.DataFrame:
    values, _ = _signal_values_and_times_for_window(signal_data, start_seconds, end_seconds)
    return values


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


def _subwindow_bounds(start_seconds: float, end_seconds: float, subwindow_seconds: float) -> list[tuple[float, float]]:
    if subwindow_seconds <= 0:
        raise ValueError("EDA motion subwindow seconds must be positive.")
    if end_seconds <= start_seconds:
        return []
    bounds: list[tuple[float, float]] = []
    current = start_seconds
    while current < end_seconds:
        next_end = min(current + subwindow_seconds, end_seconds)
        if next_end > current:
            bounds.append((current, next_end))
        current = next_end
    return bounds


def _acc_motion_series_for_window(
    acc_signal: Signal | None, start_seconds: float, end_seconds: float
) -> tuple[np.ndarray, np.ndarray]:
    if acc_signal is None:
        return np.array([]), np.array([])
    window, times = _signal_values_and_times_for_window(acc_signal, start_seconds, end_seconds)
    if window.empty or not {"acc_x", "acc_y", "acc_z"}.issubset(window.columns):
        return np.array([]), np.array([])
    axes = [
        _safe_filter(window[column].to_numpy(dtype=float), acc_signal.sampling_rate, 0.5, "high")
        for column in ["acc_x", "acc_y", "acc_z"]
    ]
    return times, np.sqrt((np.vstack(axes).T**2).sum(axis=1))


def _adaptive_motion_cutoff(energies: np.ndarray, cutoff_mad: float) -> float:
    finite = energies[np.isfinite(energies)]
    if finite.size == 0:
        return np.nan
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    if mad <= 1e-12:
        return median
    return median + cutoff_mad * 1.4826 * mad


def _eda_motion_cleaning_features(
    total_subwindows: int,
    clean_subwindows: int,
    energies: np.ndarray,
    cutoff: float,
    insufficient_clean_data: bool,
) -> dict[str, float]:
    finite = energies[np.isfinite(energies)]
    clean_fraction = clean_subwindows / total_subwindows if total_subwindows else np.nan
    return {
        "eda_motion_subwindows_total": float(total_subwindows),
        "eda_motion_subwindows_clean": float(clean_subwindows),
        "eda_motion_clean_fraction": float(clean_fraction) if np.isfinite(clean_fraction) else np.nan,
        "eda_motion_energy_mean": float(np.mean(finite)) if finite.size else np.nan,
        "eda_motion_energy_max": float(np.max(finite)) if finite.size else np.nan,
        "eda_motion_energy_cutoff": float(cutoff) if np.isfinite(cutoff) else np.nan,
        "eda_motion_cleaned": float(clean_subwindows < total_subwindows) if total_subwindows else 0.0,
        "eda_motion_insufficient_clean": float(insufficient_clean_data),
    }


def _low_motion_eda_values(
    eda_signal: Signal,
    acc_signal: Signal | None,
    start_seconds: float,
    end_seconds: float,
    subwindow_seconds: float,
    cutoff_mad: float,
    min_clean_fraction: float,
) -> tuple[np.ndarray, dict[str, float]]:
    if cutoff_mad < 0:
        raise ValueError("EDA motion cutoff MAD must be non-negative.")
    if not 0 <= min_clean_fraction <= 1:
        raise ValueError("EDA minimum clean fraction must be in the interval [0, 1].")

    eda_window, eda_times = _signal_values_and_times_for_window(eda_signal, start_seconds, end_seconds)
    column = "eda" if "eda" in eda_window else None
    values = eda_window[column].to_numpy(dtype=float) if column else np.array([])
    if values.size == 0:
        return values, _eda_motion_cleaning_features(0, 0, np.array([]), np.nan, False)

    acc_times, acc_motion = _acc_motion_series_for_window(acc_signal, start_seconds, end_seconds)
    bounds = _subwindow_bounds(start_seconds, end_seconds, subwindow_seconds)
    if acc_motion.size == 0 or acc_times.size == 0 or not bounds:
        return values, _eda_motion_cleaning_features(0, 0, np.array([]), np.nan, False)

    energies = []
    for sub_start, sub_end in bounds:
        mask = (acc_times >= sub_start) & (acc_times < sub_end)
        subwindow_motion = acc_motion[mask]
        energies.append(float(np.nanmean(subwindow_motion**2)) if subwindow_motion.size else np.nan)
    energy_values = np.asarray(energies, dtype=float)
    cutoff = _adaptive_motion_cutoff(energy_values, cutoff_mad)
    clean_bounds = [
        (sub_start, sub_end)
        for (sub_start, sub_end), energy in zip(bounds, energy_values, strict=False)
        if np.isfinite(energy) and np.isfinite(cutoff) and energy <= cutoff
    ]
    clean_fraction = len(clean_bounds) / len(bounds) if bounds else 0.0
    insufficient_clean_data = clean_fraction < min_clean_fraction
    quality_features = _eda_motion_cleaning_features(
        len(bounds), len(clean_bounds), energy_values, cutoff, insufficient_clean_data
    )
    if insufficient_clean_data:
        return np.array([], dtype=float), quality_features

    keep = np.zeros_like(eda_times, dtype=bool)
    for sub_start, sub_end in clean_bounds:
        keep |= (eda_times >= sub_start) & (eda_times < sub_end)
    return values[keep], quality_features


def _eda_features_from_values(values: np.ndarray, sampling_rate: float | None) -> dict[str, float]:
    values = _safe_filter(values, sampling_rate, 1.9, "low")
    features = _series_stats("eda", values)
    features.update(_eda_scr_features(values, sampling_rate))
    features.update(_trendline_features(values, sampling_rate))
    return features


def _eda_scr_features(values: np.ndarray, sampling_rate: float | None) -> dict[str, float]:
    values = _fill_missing(values)
    empty_features = {
        "eda_peak_count": np.nan,
        "eda_peak_rate": np.nan,
        "eda_peak_amplitude_mean": np.nan,
        "eda_slope_max": np.nan,
        "eda_rise_time_proxy": np.nan,
        "eda_auc": np.nan,
    }
    if values.size == 0 or np.all(np.isnan(values)):
        return empty_features

    sample_rate = float(sampling_rate) if sampling_rate is not None and sampling_rate > 0 else None
    seconds_per_sample = 1.0 / sample_rate if sample_rate else 1.0
    duration_seconds = values.size * seconds_per_sample
    if duration_seconds <= 0:
        return empty_features

    tonic = _safe_filter(values, sample_rate, EDA_TONIC_CUTOFF_HZ, "low") if sample_rate else np.full_like(values, np.nanmean(values))
    phasic = values - tonic
    positive_phasic = np.clip(phasic, a_min=0.0, a_max=None)
    slope = np.diff(values) / seconds_per_sample if values.size > 1 else np.array([])

    finite_phasic = phasic[np.isfinite(phasic)]
    if finite_phasic.size == 0:
        return empty_features
    phasic_mad = float(np.median(np.abs(finite_phasic - np.median(finite_phasic))))
    prominence = max(EDA_MIN_PEAK_PROMINENCE, 1.4826 * phasic_mad)
    distance = max(1, int(round(sample_rate))) if sample_rate else 1
    peaks, peak_properties = signal.find_peaks(positive_phasic, prominence=prominence, distance=distance)

    peak_count = int(len(peaks))
    peak_rate = peak_count / (duration_seconds / 60.0)
    peak_prominences = peak_properties.get("prominences", np.array([], dtype=float))
    peak_amplitude_mean = float(np.mean(peak_prominences)) if peak_prominences.size else np.nan

    rise_times: list[float] = []
    rise_lookback_samples = max(1, int(round(EDA_RISE_LOOKBACK_SECONDS * sample_rate))) if sample_rate else values.size
    for peak in peaks:
        if peak <= 0:
            continue
        local_start = max(0, int(peak) - rise_lookback_samples)
        local_pre_peak = positive_phasic[local_start : int(peak) + 1]
        trough = local_start + int(np.argmin(local_pre_peak))
        rise_times.append(float((peak - trough) * seconds_per_sample))

    slope_max = float(np.max(slope)) if slope.size else 0.0
    auc = float(np.trapezoid(positive_phasic, dx=seconds_per_sample))
    return {
        "eda_peak_count": float(peak_count),
        "eda_peak_rate": float(peak_rate),
        "eda_peak_amplitude_mean": peak_amplitude_mean,
        "eda_slope_max": 0.0 if abs(slope_max) < EDA_NUMERIC_ZERO else slope_max,
        "eda_rise_time_proxy": float(np.mean(rise_times)) if rise_times else np.nan,
        "eda_auc": 0.0 if abs(auc) < EDA_NUMERIC_ZERO else auc,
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


def _features_for_signal(
    signal_data: Signal,
    start_seconds: float,
    end_seconds: float,
    acc_signal: Signal | None = None,
    eda_motion_cleaning: bool = True,
    eda_motion_subwindow_seconds: float = EDA_MOTION_SUBWINDOW_SECONDS,
    eda_motion_cutoff_mad: float = EDA_MOTION_CUTOFF_MAD,
    eda_min_clean_fraction: float = EDA_MIN_CLEAN_FRACTION,
) -> dict[str, float]:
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
        if eda_motion_cleaning:
            values, quality_features = _low_motion_eda_values(
                signal_data,
                acc_signal,
                start_seconds,
                end_seconds,
                eda_motion_subwindow_seconds,
                eda_motion_cutoff_mad,
                eda_min_clean_fraction,
            )
            features.update(quality_features)
        features.update(_eda_features_from_values(values, signal_data.sampling_rate))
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


def _eda_segment_trend(
    segment: LabeledSegment,
    eda_motion_cleaning: bool,
    eda_motion_subwindow_seconds: float,
    eda_motion_cutoff_mad: float,
    eda_min_clean_fraction: float,
) -> dict[str, float]:
    if "EDA" in segment.dropped_signals:
        return {}
    eda_signal = segment.session.signals.get("EDA")
    if eda_signal is None:
        return {}
    if not eda_motion_cleaning:
        return _single_column_segment_trend(
            segment,
            signal_name="EDA",
            column_name="eda",
            feature_prefix="eda_paper_trend",
            lowpass_cutoff=1.9,
        )

    values, _ = _low_motion_eda_values(
        eda_signal,
        segment.session.signals.get("ACC") if "ACC" not in segment.dropped_signals else None,
        segment.start_seconds,
        segment.end_seconds,
        eda_motion_subwindow_seconds,
        eda_motion_cutoff_mad,
        eda_min_clean_fraction,
    )
    values = _safe_filter(values, eda_signal.sampling_rate, 1.9, "low")
    return _trendline_features(values, eda_signal.sampling_rate, prefix="eda_paper_trend")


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


def _paper_trend_features_for_segment(
    segment: LabeledSegment,
    eda_motion_cleaning: bool = True,
    eda_motion_subwindow_seconds: float = EDA_MOTION_SUBWINDOW_SECONDS,
    eda_motion_cutoff_mad: float = EDA_MOTION_CUTOFF_MAD,
    eda_min_clean_fraction: float = EDA_MIN_CLEAN_FRACTION,
) -> dict[str, float]:
    features: dict[str, float] = {}
    features.update(
        _eda_segment_trend(
            segment,
            eda_motion_cleaning,
            eda_motion_subwindow_seconds,
            eda_motion_cutoff_mad,
            eda_min_clean_fraction,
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


def features_for_segment(
    segment: LabeledSegment,
    window_seconds: float,
    overlap: float,
    eda_motion_cleaning: bool = True,
    eda_motion_subwindow_seconds: float = EDA_MOTION_SUBWINDOW_SECONDS,
    eda_motion_cutoff_mad: float = EDA_MOTION_CUTOFF_MAD,
    eda_min_clean_fraction: float = EDA_MIN_CLEAN_FRACTION,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rows: list[dict[str, object]] = []
    report_rows: list[dict[str, object]] = []
    paper_trend_features = _paper_trend_features_for_segment(
        segment,
        eda_motion_cleaning=eda_motion_cleaning,
        eda_motion_subwindow_seconds=eda_motion_subwindow_seconds,
        eda_motion_cutoff_mad=eda_motion_cutoff_mad,
        eda_min_clean_fraction=eda_min_clean_fraction,
    )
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
            row.update(
                _features_for_signal(
                    signal_data,
                    start_seconds,
                    end_seconds,
                    acc_signal=segment.session.signals.get("ACC") if "ACC" not in segment.dropped_signals else None,
                    eda_motion_cleaning=eda_motion_cleaning,
                    eda_motion_subwindow_seconds=eda_motion_subwindow_seconds,
                    eda_motion_cutoff_mad=eda_motion_cutoff_mad,
                    eda_min_clean_fraction=eda_min_clean_fraction,
                )
            )
            if signal_name == "EDA" and eda_motion_cleaning and "eda_motion_subwindows_total" in row:
                total = row["eda_motion_subwindows_total"]
                clean = row["eda_motion_subwindows_clean"]
                insufficient = bool(row["eda_motion_insufficient_clean"])
                if total and (clean < total or insufficient):
                    report_rows.append(
                        {
                            "subject": segment.subject,
                            "stage": segment.stage,
                            "window_start": start_seconds,
                            "action": "clean_eda_motion_artifacts",
                            "reason": "EDA features computed from low-ACC-motion subwindows",
                            "eda_motion_subwindows_total": total,
                            "eda_motion_subwindows_clean": clean,
                            "eda_motion_clean_fraction": row["eda_motion_clean_fraction"],
                            "eda_motion_insufficient_clean": insufficient,
                        }
                    )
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
    eda_motion_cleaning: bool = True,
    eda_motion_subwindow_seconds: float = EDA_MOTION_SUBWINDOW_SECONDS,
    eda_motion_cutoff_mad: float = EDA_MOTION_CUTOFF_MAD,
    eda_min_clean_fraction: float = EDA_MIN_CLEAN_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    segments, report_rows = build_labeled_segments(wearable_root, full_signal_model=full_signal_model)
    feature_rows: list[dict[str, object]] = []
    for segment in segments:
        rows, segment_report = features_for_segment(
            segment,
            window_seconds,
            overlap,
            eda_motion_cleaning=eda_motion_cleaning,
            eda_motion_subwindow_seconds=eda_motion_subwindow_seconds,
            eda_motion_cutoff_mad=eda_motion_cutoff_mad,
            eda_min_clean_fraction=eda_min_clean_fraction,
        )
        feature_rows.extend(rows)
        report_rows.extend(segment_report)
    features = pd.DataFrame(feature_rows)
    if baseline_normalize:
        features = _add_baseline_normalized_features(features)
    report = pd.DataFrame(report_rows)
    return features, report
