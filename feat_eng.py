"""Feature engineering for the wearable stress-induction dataset.

Builds a per-window feature table from the STRESS sessions of the
PhysioNet Wearable Device Dataset (Hongn et al., 2025). Each row in the
output is one 60s window (30s overlap) tagged with the participant's
self-reported stress score for the protocol stage containing the window
midpoint, plus rich physiological features and per-subject z-scored
versions ready for Random Forest / Gradient Boosting training.

Run as a script to generate ``features_stress.csv`` next to this file::

    python feat_eng.py

The tonic/phasic EDA split here is a lightweight Butterworth low-pass
approximation of SCL/SCR (in lieu of cvxEDA) so we keep the dependency
surface small (numpy, pandas, scipy only).
"""

from __future__ import annotations

import datetime as _dt
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import signal as sp_signal


# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "wearable-data" / "Wearable_Dataset" / "STRESS"
LABELS_V1 = PROJECT_ROOT / "wearable-data" / "Stress_Level_v1.csv"
LABELS_V2 = PROJECT_ROOT / "wearable-data" / "Stress_Level_v2.csv"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "features_stress.csv"

WINDOW_S = 60
STEP_S = 30

# Hard skips per wearable-data/data_constraints.txt.
SKIP_SUBJECTS: set[str] = {"S02"}

# Per-subject signals to mark as invalid (will produce NaN feature columns).
INVALID_SIGNALS: dict[str, set[str]] = {
    "f07": {"BVP", "HR", "IBI", "TEMP"},
}

# Tag-index -> stage mapping. After we prepend the session start at index 0,
# V1 has 13 indices (start + 12 button presses) and V2 has 10 indices
# (start + 9 button presses). Intervals not listed here (e.g. brief
# transitions between opinion tasks) carry no self-report and are dropped.
# Order is taken from the official Wearable_Dataset.ipynb visualisation
# (cells around lines 300-315).
STAGE_MAP_V1: list[tuple[int, int, str]] = [
    (1, 3, "Baseline"),
    (3, 4, "Stroop"),
    (4, 5, "First Rest"),
    (5, 6, "TMCT"),
    (6, 7, "Second Rest"),
    (7, 8, "Real Opinion"),
    (9, 10, "Opposite Opinion"),
    (11, 12, "Subtract"),
]

STAGE_MAP_V2: list[tuple[int, int, str]] = [
    (1, 2, "Baseline"),
    (2, 3, "TMCT"),
    (3, 4, "First Rest"),
    (4, 5, "Real Opinion"),
    (6, 7, "Opposite Opinion"),
    (7, 8, "Second Rest"),
    (8, 9, "Subtract"),
]

# 3-class binning of the integer stress score.
LABEL_BINS: dict[str, tuple[int, int]] = {
    "Low": (1, 3),
    "Medium": (4, 6),
    "High": (7, 10),
}

# Sampling rates published in Data_Dictionary.csv.
FS_EDA = 4
FS_TEMP = 4
FS_BVP = 64
FS_HR = 1
FS_ACC = 32

_SUBJECT_DIR_RE = re.compile(r"^(S|f)\d{2}(_[ab])?$")


# ---------------------------------------------------------------------------
# Empatica E4 file loaders
# ---------------------------------------------------------------------------

def _parse_utc(value: str) -> _dt.datetime:
    return _dt.datetime.strptime(value.strip(), "%Y-%m-%d %H:%M:%S")


def _load_e4_signal(path: Path) -> tuple[_dt.datetime, float, np.ndarray]:
    """Load a single-column Empatica signal (EDA, BVP, HR, TEMP).

    Row 0 = ISO timestamp, row 1 = sampling rate in Hz, rest = samples.
    """

    df = pd.read_csv(path, header=None)
    start = _parse_utc(str(df.iloc[0, 0]))
    fs = float(df.iloc[1, 0])
    values = df.iloc[2:, 0].to_numpy(dtype=float)
    return start, fs, values


def _load_e4_acc(path: Path) -> tuple[_dt.datetime, float, np.ndarray]:
    """Load the 3-axis accelerometer file (units: 1/64 g)."""

    df = pd.read_csv(path, header=None)
    start = _parse_utc(str(df.iloc[0, 0]))
    fs = float(df.iloc[1, 0])
    xyz = df.iloc[2:, :3].to_numpy(dtype=float)
    return start, fs, xyz


def _load_e4_ibi(path: Path) -> tuple[_dt.datetime | None, pd.DataFrame]:
    """Load the inter-beat-interval file.

    Row 0 holds two identical session-start timestamps (no header). The
    remaining rows are ``(t_offset_seconds, ibi_seconds)`` events.
    Returns an empty DataFrame for empty files (e.g. S01 anaerobic IBI).
    """

    try:
        df = pd.read_csv(path, header=None)
    except pd.errors.EmptyDataError:
        return None, pd.DataFrame(columns=["t_offset_s", "ibi_s"])

    if df.empty:
        return None, pd.DataFrame(columns=["t_offset_s", "ibi_s"])

    start = _parse_utc(str(df.iloc[0, 0]))
    body = df.iloc[1:, :2].copy()
    body.columns = ["t_offset_s", "ibi_s"]
    body["t_offset_s"] = pd.to_numeric(body["t_offset_s"], errors="coerce")
    body["ibi_s"] = pd.to_numeric(body["ibi_s"], errors="coerce")
    body = body.dropna().reset_index(drop=True)
    return start, body


def _load_e4_tags(path: Path, session_start: _dt.datetime) -> list[float]:
    """Load button-press tags as seconds-from-session-start.

    Mirrors the official notebook by prepending the session start at
    index 0 so ``STAGE_MAP_*`` indices line up with the published spans.
    Returns ``[0.0]`` for an empty / missing tags file.
    """

    try:
        df = pd.read_csv(path, header=None)
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return [0.0]

    out = [0.0]
    for value in df.iloc[:, 0]:
        try:
            ts = _parse_utc(str(value))
        except (ValueError, TypeError):
            continue
        out.append((ts - session_start).total_seconds())
    return out


# ---------------------------------------------------------------------------
# Stress label loading
# ---------------------------------------------------------------------------

def _load_stress_labels(version: str) -> pd.DataFrame:
    """Load the self-reported stress score table (rows=subject, cols=stage)."""

    path = LABELS_V1 if version == "V1" else LABELS_V2
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str).str.strip()
    df.columns = [c.strip() for c in df.columns]
    return df


def _stage_score(labels: pd.DataFrame, subject: str, stage: str) -> float | None:
    if subject not in labels.index or stage not in labels.columns:
        return None
    val = labels.at[subject, stage]
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Subject / session enumeration
# ---------------------------------------------------------------------------

def _list_session_dirs(data_root: Path) -> list[Path]:
    out = []
    for child in sorted(data_root.iterdir()):
        if child.is_dir() and _SUBJECT_DIR_RE.match(child.name):
            out.append(child)
    return out


def _subject_id(session_dir_name: str) -> str:
    """Strip the optional ``_a`` / ``_b`` suffix to get the underlying subject."""

    return session_dir_name.split("_")[0]


def _protocol_version(subject: str) -> str:
    return "V1" if subject.startswith("S") else "V2"


# ---------------------------------------------------------------------------
# Loading a single session
# ---------------------------------------------------------------------------

def _load_session(session_dir: Path) -> dict | None:
    """Load every Empatica file for one session into a single dict.

    Returns ``None`` if the session is unusable (e.g. EDA missing).
    Honours :data:`INVALID_SIGNALS` by setting blocked signals to ``None``.
    """

    subject = _subject_id(session_dir.name)
    invalid = INVALID_SIGNALS.get(subject, set())

    eda_path = session_dir / "EDA.csv"
    if not eda_path.exists():
        return None
    eda_start, eda_fs, eda_values = _load_e4_signal(eda_path)

    def _maybe_signal(name: str, loader):
        if name in invalid:
            return None
        path = session_dir / f"{name}.csv"
        if not path.exists():
            return None
        try:
            return loader(path)
        except Exception:
            return None

    bvp = _maybe_signal("BVP", _load_e4_signal)
    hr = _maybe_signal("HR", _load_e4_signal)
    temp = _maybe_signal("TEMP", _load_e4_signal)
    acc = _maybe_signal("ACC", _load_e4_acc)
    if "IBI" in invalid:
        ibi = (None, pd.DataFrame(columns=["t_offset_s", "ibi_s"]))
    else:
        ibi_path = session_dir / "IBI.csv"
        ibi = _load_e4_ibi(ibi_path) if ibi_path.exists() else (None, pd.DataFrame(columns=["t_offset_s", "ibi_s"]))

    tags = _load_e4_tags(session_dir / "tags.csv", eda_start)

    return {
        "subject": subject,
        "session_id": session_dir.name,
        "version": _protocol_version(subject),
        "session_start": eda_start,
        "eda": (eda_fs, eda_values),
        "bvp": (bvp[1], bvp[2]) if bvp is not None else None,
        "hr": (hr[1], hr[2]) if hr is not None else None,
        "temp": (temp[1], temp[2]) if temp is not None else None,
        "acc": (acc[1], acc[2]) if acc is not None else None,
        "ibi": ibi[1],
        "tags": tags,
    }


# ---------------------------------------------------------------------------
# Stage assignment
# ---------------------------------------------------------------------------

def _build_stage_intervals(
    session: dict,
    labels_v1: pd.DataFrame,
    labels_v2: pd.DataFrame,
) -> list[tuple[float, float, str, float]]:
    """Return ``[(t_start_s, t_end_s, stage_name, stress_score), ...]``.

    Special case: ``f14_a`` only contains baseline (the protocol's first
    bluetooth-loss recovery), so we synthesise a single Baseline interval
    spanning the whole session. ``f14_b`` is treated as a normal V2
    session because the protocol was restarted from baseline.
    """

    subject = session["subject"]
    version = session["version"]
    tags = session["tags"]

    if session["session_id"] == "f14_a":
        eda_fs, eda_values = session["eda"]
        t_end = len(eda_values) / eda_fs
        score = _stage_score(labels_v2, subject, "Baseline")
        if score is None:
            return []
        return [(0.0, t_end, "Baseline", score)]

    stage_map = STAGE_MAP_V1 if version == "V1" else STAGE_MAP_V2
    labels = labels_v1 if version == "V1" else labels_v2

    intervals: list[tuple[float, float, str, float]] = []
    for i_start, i_end, stage_name in stage_map:
        if i_start >= len(tags) or i_end >= len(tags):
            continue
        t_start = tags[i_start]
        t_end = tags[i_end]
        if not (t_end > t_start):
            continue
        score = _stage_score(labels, subject, stage_name)
        if score is None:
            continue
        intervals.append((t_start, t_end, stage_name, score))
    return intervals


def _assign_stage(
    midpoint_s: float,
    intervals: list[tuple[float, float, str, float]],
) -> tuple[str, float] | None:
    for t_start, t_end, name, score in intervals:
        if t_start <= midpoint_s < t_end:
            return name, score
    return None


# ---------------------------------------------------------------------------
# Windowing helpers
# ---------------------------------------------------------------------------

def _session_end_seconds(session: dict) -> float:
    """Time (s) at which the shortest available signal runs out."""

    eda_fs, eda_values = session["eda"]
    ends = [len(eda_values) / eda_fs]
    for key, fs_default in (("bvp", FS_BVP), ("hr", FS_HR), ("temp", FS_TEMP)):
        sig = session.get(key)
        if sig is not None:
            fs, values = sig
            ends.append(len(values) / fs)
    acc = session.get("acc")
    if acc is not None:
        fs, values = acc
        ends.append(len(values) / fs)
    return float(min(ends)) if ends else 0.0


def _window_starts(t_end: float, window_s: int, step_s: int) -> Iterable[float]:
    start = 0.0
    while start + window_s <= t_end + 1e-9:
        yield start
        start += step_s


def _slice_signal(values: np.ndarray, fs: float, start_s: float, window_s: int) -> np.ndarray:
    i0 = int(round(start_s * fs))
    i1 = i0 + int(round(window_s * fs))
    return values[i0:i1]


# ---------------------------------------------------------------------------
# Per-signal feature extractors
# ---------------------------------------------------------------------------

_NAN_PLACEHOLDER = float("nan")


def _safe_stats(prefix: str, x: np.ndarray) -> dict[str, float]:
    if x is None or len(x) == 0 or np.all(np.isnan(x)):
        return {f"{prefix}_{s}": _NAN_PLACEHOLDER for s in ("mean", "std", "min", "max")}
    return {
        f"{prefix}_mean": float(np.nanmean(x)),
        f"{prefix}_std": float(np.nanstd(x, ddof=0)),
        f"{prefix}_min": float(np.nanmin(x)),
        f"{prefix}_max": float(np.nanmax(x)),
    }


def _slope(x: np.ndarray, fs: float) -> float:
    if x is None or len(x) < 2 or np.all(np.isnan(x)):
        return _NAN_PLACEHOLDER
    t = np.arange(len(x), dtype=float) / fs
    finite = np.isfinite(x)
    if finite.sum() < 2:
        return _NAN_PLACEHOLDER
    coeffs = np.polyfit(t[finite], x[finite], 1)
    return float(coeffs[0])


def _eda_features(
    eda: np.ndarray | None,
    scl: np.ndarray | None,
    scr: np.ndarray | None,
) -> dict[str, float]:
    feats: dict[str, float] = {}
    feats.update(_safe_stats("eda", eda if eda is not None else np.array([])))
    if eda is None or len(eda) == 0:
        feats.update({
            "eda_range": _NAN_PLACEHOLDER,
            "eda_slope": _NAN_PLACEHOLDER,
            "eda_scl_mean": _NAN_PLACEHOLDER,
            "eda_scl_slope": _NAN_PLACEHOLDER,
            "eda_scr_mean": _NAN_PLACEHOLDER,
            "eda_scr_std": _NAN_PLACEHOLDER,
            "eda_scr_peak_count": _NAN_PLACEHOLDER,
            "eda_scr_amp_mean": _NAN_PLACEHOLDER,
        })
        return feats

    feats["eda_range"] = float(np.nanmax(eda) - np.nanmin(eda))
    feats["eda_slope"] = _slope(eda, FS_EDA)

    if scl is None or len(scl) == 0:
        feats["eda_scl_mean"] = _NAN_PLACEHOLDER
        feats["eda_scl_slope"] = _NAN_PLACEHOLDER
    else:
        feats["eda_scl_mean"] = float(np.nanmean(scl))
        feats["eda_scl_slope"] = _slope(scl, FS_EDA)

    if scr is None or len(scr) == 0:
        feats["eda_scr_mean"] = _NAN_PLACEHOLDER
        feats["eda_scr_std"] = _NAN_PLACEHOLDER
        feats["eda_scr_peak_count"] = _NAN_PLACEHOLDER
        feats["eda_scr_amp_mean"] = _NAN_PLACEHOLDER
    else:
        feats["eda_scr_mean"] = float(np.nanmean(scr))
        feats["eda_scr_std"] = float(np.nanstd(scr, ddof=0))
        peaks, props = sp_signal.find_peaks(scr, height=0.01)
        feats["eda_scr_peak_count"] = float(len(peaks))
        if len(peaks) > 0:
            feats["eda_scr_amp_mean"] = float(np.mean(props["peak_heights"]))
        else:
            feats["eda_scr_amp_mean"] = 0.0
    return feats


def _temp_features(temp: np.ndarray | None) -> dict[str, float]:
    feats = _safe_stats("temp", temp if temp is not None else np.array([]))
    if temp is None or len(temp) == 0:
        feats["temp_slope"] = _NAN_PLACEHOLDER
    else:
        feats["temp_slope"] = _slope(temp, FS_TEMP)
    return feats


def _hr_features(hr: np.ndarray | None) -> dict[str, float]:
    return _safe_stats("hr", hr if hr is not None else np.array([]))


def _ibi_features(ibi_window: pd.DataFrame) -> dict[str, float]:
    if ibi_window is None or len(ibi_window) < 2:
        return {
            "ibi_mean": _NAN_PLACEHOLDER,
            "ibi_sdnn": _NAN_PLACEHOLDER,
            "hrv_rmssd": _NAN_PLACEHOLDER,
            "hrv_pnn50": _NAN_PLACEHOLDER,
            "ibi_count": float(0 if ibi_window is None else len(ibi_window)),
        }
    ibi_s = ibi_window["ibi_s"].to_numpy(dtype=float)
    ibi_ms = ibi_s * 1000.0
    diffs = np.diff(ibi_ms)
    rmssd = float(np.sqrt(np.mean(diffs ** 2))) if len(diffs) > 0 else _NAN_PLACEHOLDER
    pnn50 = float(np.mean(np.abs(diffs) > 50.0) * 100.0) if len(diffs) > 0 else _NAN_PLACEHOLDER
    return {
        "ibi_mean": float(np.mean(ibi_s)),
        "ibi_sdnn": float(np.std(ibi_ms, ddof=0)),
        "hrv_rmssd": rmssd,
        "hrv_pnn50": pnn50,
        "ibi_count": float(len(ibi_window)),
    }


def _bvp_features(bvp: np.ndarray | None) -> dict[str, float]:
    if bvp is None or len(bvp) == 0:
        return {
            "bvp_mean": _NAN_PLACEHOLDER,
            "bvp_std": _NAN_PLACEHOLDER,
            "bvp_lf_power": _NAN_PLACEHOLDER,
            "bvp_hf_power": _NAN_PLACEHOLDER,
            "bvp_lf_hf_ratio": _NAN_PLACEHOLDER,
        }
    feats = {
        "bvp_mean": float(np.nanmean(bvp)),
        "bvp_std": float(np.nanstd(bvp, ddof=0)),
    }
    nperseg = min(1024, len(bvp))
    if nperseg < 64:
        feats.update({
            "bvp_lf_power": _NAN_PLACEHOLDER,
            "bvp_hf_power": _NAN_PLACEHOLDER,
            "bvp_lf_hf_ratio": _NAN_PLACEHOLDER,
        })
        return feats
    freqs, psd = sp_signal.welch(bvp, fs=FS_BVP, nperseg=nperseg)
    lf_mask = (freqs >= 0.04) & (freqs < 0.15)
    hf_mask = (freqs >= 0.15) & (freqs < 0.40)
    lf = float(np.trapezoid(psd[lf_mask], freqs[lf_mask])) if lf_mask.any() else _NAN_PLACEHOLDER
    hf = float(np.trapezoid(psd[hf_mask], freqs[hf_mask])) if hf_mask.any() else _NAN_PLACEHOLDER
    feats["bvp_lf_power"] = lf
    feats["bvp_hf_power"] = hf
    if hf and hf > 0 and not np.isnan(lf):
        feats["bvp_lf_hf_ratio"] = lf / hf
    else:
        feats["bvp_lf_hf_ratio"] = _NAN_PLACEHOLDER
    return feats


def _acc_features(acc_xyz: np.ndarray | None) -> tuple[dict[str, float], float]:
    """Return ACC features and the magnitude-std (used for motion flag)."""

    if acc_xyz is None or len(acc_xyz) == 0:
        return (
            {"acc_mag_mean": _NAN_PLACEHOLDER, "acc_mag_std": _NAN_PLACEHOLDER, "acc_mag_max": _NAN_PLACEHOLDER},
            _NAN_PLACEHOLDER,
        )
    mag = np.linalg.norm(acc_xyz, axis=1) / 64.0
    std_g = float(np.nanstd(mag, ddof=0))
    return (
        {
            "acc_mag_mean": float(np.nanmean(mag)),
            "acc_mag_std": std_g,
            "acc_mag_max": float(np.nanmax(mag)),
        },
        std_g,
    )


# ---------------------------------------------------------------------------
# Tonic / phasic decomposition (whole-session, applied once)
# ---------------------------------------------------------------------------

def _split_eda_tonic_phasic(eda: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Approximate SCL/SCR split via a 0.05 Hz Butterworth low-pass.

    Returns ``(scl, scr)`` where ``scr = eda - scl``. Falls back to
    no-op (scl = eda, scr = zeros) if the signal is too short to
    filter.
    """

    if eda is None or len(eda) < 10:
        return eda.copy() if eda is not None else np.array([]), np.zeros_like(eda) if eda is not None else np.array([])
    cutoff = 0.05
    nyq = fs / 2.0
    wn = cutoff / nyq
    sos = sp_signal.butter(2, wn, btype="low", output="sos")
    try:
        scl = sp_signal.sosfiltfilt(sos, eda)
    except ValueError:
        return eda.copy(), np.zeros_like(eda)
    scr = eda - scl
    return scl, scr


# ---------------------------------------------------------------------------
# Per-window artifact flagging
# ---------------------------------------------------------------------------

def _flag_artifacts(
    eda_win: np.ndarray | None,
    hr_win: np.ndarray | None,
    acc_mag_std: float,
    eda_std: float,
    expected_eda_len: int,
    hr_expected: bool,
) -> dict[str, bool]:
    flags = {
        "flag_eda_flatline": False,
        "flag_eda_dropout": False,
        "flag_motion": False,
        "flag_hr_missing": False,
        "flag_short_session": False,
    }
    if eda_win is None or len(eda_win) == 0:
        flags["flag_eda_flatline"] = True
        flags["flag_eda_dropout"] = True
    else:
        if len(eda_win) < expected_eda_len:
            flags["flag_short_session"] = True
        if not np.isnan(eda_std) and eda_std < 1e-4:
            flags["flag_eda_flatline"] = True
        dropout_frac = float(np.mean(eda_win <= 0.01))
        if dropout_frac > 0.10:
            flags["flag_eda_dropout"] = True
    if not np.isnan(acc_mag_std) and acc_mag_std > 0.2:
        flags["flag_motion"] = True
    if hr_expected and (hr_win is None or len(hr_win) == 0 or np.all(np.isnan(hr_win))):
        flags["flag_hr_missing"] = True
    return flags


# ---------------------------------------------------------------------------
# Per-window feature extraction
# ---------------------------------------------------------------------------

def _extract_window_features(
    session: dict,
    scl_full: np.ndarray | None,
    scr_full: np.ndarray | None,
    start_s: float,
    window_s: int,
) -> dict[str, float]:
    """Run every signal-specific extractor on the slice ``[start_s, start_s+window_s)``."""

    eda_fs, eda_values = session["eda"]
    eda_win = _slice_signal(eda_values, eda_fs, start_s, window_s)
    scl_win = _slice_signal(scl_full, eda_fs, start_s, window_s) if scl_full is not None else None
    scr_win = _slice_signal(scr_full, eda_fs, start_s, window_s) if scr_full is not None else None

    bvp_win = None
    if session.get("bvp") is not None:
        fs, values = session["bvp"]
        bvp_win = _slice_signal(values, fs, start_s, window_s)

    hr_win = None
    if session.get("hr") is not None:
        fs, values = session["hr"]
        hr_win = _slice_signal(values, fs, start_s, window_s)

    temp_win = None
    if session.get("temp") is not None:
        fs, values = session["temp"]
        temp_win = _slice_signal(values, fs, start_s, window_s)

    acc_win = None
    if session.get("acc") is not None:
        fs, values = session["acc"]
        acc_win = _slice_signal(values, fs, start_s, window_s)

    end_s = start_s + window_s
    ibi_df = session["ibi"]
    if ibi_df is None or ibi_df.empty:
        ibi_win = pd.DataFrame(columns=["t_offset_s", "ibi_s"])
    else:
        ibi_win = ibi_df[(ibi_df["t_offset_s"] >= start_s) & (ibi_df["t_offset_s"] < end_s)]

    feats: dict[str, float] = {}
    feats.update(_eda_features(eda_win, scl_win, scr_win))
    feats.update(_temp_features(temp_win))
    feats.update(_hr_features(hr_win))
    feats.update(_ibi_features(ibi_win))
    feats.update(_bvp_features(bvp_win))
    acc_feats, acc_mag_std = _acc_features(acc_win)
    feats.update(acc_feats)

    invalid = INVALID_SIGNALS.get(session["subject"], set())
    flags = _flag_artifacts(
        eda_win,
        hr_win,
        acc_mag_std,
        feats.get("eda_std", _NAN_PLACEHOLDER),
        expected_eda_len=int(round(window_s * eda_fs)),
        hr_expected="HR" not in invalid,
    )
    feats.update(flags)
    return feats


# ---------------------------------------------------------------------------
# Per-subject z-score normalization
# ---------------------------------------------------------------------------

def _zscore_per_subject(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Add ``<col>_z`` columns z-scored within each subject group."""

    def _z(x: pd.Series) -> pd.Series:
        std = x.std(ddof=0)
        if not np.isfinite(std) or std == 0:
            return pd.Series(np.zeros(len(x)), index=x.index)
        return (x - x.mean()) / std

    grouped = df.groupby("subject")[feature_cols].transform(_z)
    grouped.columns = [f"{c}_z" for c in feature_cols]
    return pd.concat([df, grouped], axis=1)


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

def _stress_class_10(score: float) -> int:
    if not np.isfinite(score):
        return -1
    return int(np.clip(round(score), 1, 10))


def _stress_class_3(score_int: int) -> str:
    if score_int < 1:
        return "Unknown"
    for label, (lo, hi) in LABEL_BINS.items():
        if lo <= score_int <= hi:
            return label
    return "Unknown"


def _add_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["stress_class_10"] = df["stress_score_raw"].apply(_stress_class_10).astype(int)
    df["stress_class_3"] = df["stress_class_10"].apply(_stress_class_3)
    return df


# ---------------------------------------------------------------------------
# Top-level orchestration
# ---------------------------------------------------------------------------

def _process_session(
    session: dict,
    labels_v1: pd.DataFrame,
    labels_v2: pd.DataFrame,
    window_s: int,
    step_s: int,
) -> list[dict]:
    intervals = _build_stage_intervals(session, labels_v1, labels_v2)
    if not intervals:
        return []

    eda_fs, eda_values = session["eda"]
    scl_full, scr_full = _split_eda_tonic_phasic(eda_values, eda_fs)

    t_end = _session_end_seconds(session)
    rows: list[dict] = []
    for start in _window_starts(t_end, window_s, step_s):
        midpoint = start + window_s / 2.0
        stage_hit = _assign_stage(midpoint, intervals)
        if stage_hit is None:
            continue
        stage_name, score = stage_hit
        feats = _extract_window_features(session, scl_full, scr_full, start, window_s)
        feats.update({
            "subject": session["subject"],
            "session_id": session["session_id"],
            "protocol_version": session["version"],
            "window_start_s": float(start),
            "window_end_s": float(start + window_s),
            "stage": stage_name,
            "stress_score_raw": float(score),
        })
        rows.append(feats)
    return rows


def build_dataset(
    data_root: Path = DATA_ROOT,
    window_s: int = WINDOW_S,
    step_s: int = STEP_S,
    keep_invalid: bool = False,
    output_csv: Path | None = DEFAULT_OUTPUT_CSV,
) -> pd.DataFrame:
    """Build the per-window stress-feature DataFrame.

    Parameters
    ----------
    data_root:
        Path to the ``STRESS`` folder.
    window_s, step_s:
        Window length and stride (seconds).
    keep_invalid:
        If True, retain rows whose ``is_valid`` is False (artifact windows).
    output_csv:
        If not None, write the resulting DataFrame to this path.
    """

    labels_v1 = _load_stress_labels("V1")
    labels_v2 = _load_stress_labels("V2")

    rows: list[dict] = []
    for session_dir in _list_session_dirs(data_root):
        subject = _subject_id(session_dir.name)
        if subject in SKIP_SUBJECTS:
            continue
        session = _load_session(session_dir)
        if session is None:
            continue
        rows.extend(_process_session(session, labels_v1, labels_v2, window_s, step_s))

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    flag_cols = [c for c in df.columns if c.startswith("flag_")]
    df["is_valid"] = ~df[flag_cols].any(axis=1)

    df = _add_targets(df)

    id_cols = [
        "subject",
        "session_id",
        "protocol_version",
        "window_start_s",
        "window_end_s",
        "stage",
    ]
    target_cols = ["stress_score_raw", "stress_class_10", "stress_class_3"]
    quality_cols = flag_cols + ["is_valid"]
    feature_cols = [c for c in df.columns if c not in set(id_cols + target_cols + quality_cols)]

    df = _zscore_per_subject(df, feature_cols)

    z_cols = [f"{c}_z" for c in feature_cols]
    df = df[id_cols + target_cols + feature_cols + z_cols + quality_cols]

    if not keep_invalid:
        df = df[df["is_valid"]].reset_index(drop=True)

    if output_csv is not None:
        df.to_csv(output_csv, index=False)

    return df


if __name__ == "__main__":
    out_df = build_dataset()
    print(f"rows: {len(out_df)}, cols: {len(out_df.columns)}")
    if not out_df.empty:
        print("\nstress_class_10 distribution:")
        print(out_df["stress_class_10"].value_counts().sort_index())
        print("\nstress_class_3 distribution:")
        print(out_df["stress_class_3"].value_counts())
        print("\nsubject coverage:")
        print(out_df.groupby("subject").size().sort_index())
