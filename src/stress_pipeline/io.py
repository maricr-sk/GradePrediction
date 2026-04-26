from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


SIGNAL_COLUMNS = {
    "ACC": ["acc_x", "acc_y", "acc_z"],
    "BVP": ["bvp"],
    "EDA": ["eda"],
    "HR": ["hr"],
    "TEMP": ["temp"],
    "IBI": ["ibi_time", "ibi_duration"],
}


@dataclass(frozen=True)
class Signal:
    name: str
    values: pd.DataFrame
    time_seconds: np.ndarray
    sampling_rate: float | None
    start_time: pd.Timestamp | None


@dataclass(frozen=True)
class Session:
    subject: str
    path: Path
    signals: dict[str, Signal]
    tags_seconds: list[float]
    start_time: pd.Timestamp | None


def parse_start_time(value: object) -> pd.Timestamp | None:
    """Parse either Unix timestamps or UTC strings from Empatica exports."""
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        numeric = float(text)
    except ValueError:
        numeric = None
    if numeric is not None and np.isfinite(numeric):
        return pd.to_datetime(numeric, unit="s", utc=True)
    parsed = pd.to_datetime(text, utc=True, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed


def _first_present(row: pd.Series) -> object:
    for value in row.tolist():
        if not pd.isna(value):
            return value
    return None


def _read_raw_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, header=None)


def read_sampled_signal(path: Path, signal_name: str, max_rows: int | None = None) -> Signal:
    raw = _read_raw_csv(path)
    if raw.empty:
        return Signal(signal_name, pd.DataFrame(), np.array([]), None, None)

    start_time = parse_start_time(_first_present(raw.iloc[0]))
    sampling_rate = float(_first_present(raw.iloc[1]))
    values = raw.iloc[2:].apply(pd.to_numeric, errors="coerce")
    if max_rows is not None:
        values = values.iloc[:max_rows]

    expected_columns = SIGNAL_COLUMNS[signal_name]
    values = values.iloc[:, : len(expected_columns)]
    values.columns = expected_columns[: values.shape[1]]
    values = values.reset_index(drop=True)
    time_seconds = np.arange(len(values), dtype=float) / sampling_rate
    return Signal(signal_name, values, time_seconds, sampling_rate, start_time)


def read_ibi_signal(path: Path, reference_start: pd.Timestamp | None = None) -> Signal:
    raw = _read_raw_csv(path)
    if raw.empty:
        return Signal("IBI", pd.DataFrame(columns=SIGNAL_COLUMNS["IBI"]), np.array([]), None, reference_start)

    first_start = parse_start_time(_first_present(raw.iloc[0]))
    if first_start is not None:
        start_time = first_start
        values = raw.iloc[1:]
    else:
        start_time = reference_start
        values = raw

    values = values.iloc[:, :2].apply(pd.to_numeric, errors="coerce")
    values.columns = SIGNAL_COLUMNS["IBI"][: values.shape[1]]
    values = values.dropna(subset=["ibi_time", "ibi_duration"], how="any").reset_index(drop=True)
    time_seconds = values["ibi_time"].to_numpy(dtype=float) if not values.empty else np.array([])
    return Signal("IBI", values, time_seconds, None, start_time)


def read_tags(path: Path, session_start: pd.Timestamp | None) -> list[float]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    raw = _read_raw_csv(path)
    tags: list[float] = []
    for value in raw.iloc[:, 0].tolist():
        parsed = parse_start_time(value)
        if parsed is None:
            continue
        if session_start is None:
            tags.append(float(len(tags)))
        else:
            tags.append((parsed - session_start).total_seconds())
    return tags


def read_session(session_path: Path, subject: str | None = None, row_limits: dict[str, int] | None = None) -> Session:
    row_limits = row_limits or {}
    subject_id = subject or session_path.name
    signals: dict[str, Signal] = {}
    reference_start: pd.Timestamp | None = None

    for signal_name in ["ACC", "BVP", "EDA", "HR", "TEMP"]:
        path = session_path / f"{signal_name}.csv"
        if not path.exists():
            continue
        signal = read_sampled_signal(path, signal_name, row_limits.get(signal_name))
        signals[signal_name] = signal
        if reference_start is None and signal.start_time is not None:
            reference_start = signal.start_time

    ibi_path = session_path / "IBI.csv"
    if ibi_path.exists():
        signals["IBI"] = read_ibi_signal(ibi_path, reference_start)

    tags = read_tags(session_path / "tags.csv", reference_start)
    return Session(subject_id, session_path, signals, tags, reference_start)


def subject_sort_key(path: Path) -> tuple[str, int, str]:
    name = path.name
    prefix = "S" if name.startswith("S") else "f"
    digits = "".join(ch for ch in name if ch.isdigit())
    return prefix, int(digits or 0), name
