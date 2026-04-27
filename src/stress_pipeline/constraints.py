from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


S02_DUPLICATE_START_ROWS = {
    "ACC": 49_545,
    "BVP": 99_091,
    "EDA": 6_195,
    "TEMP": 6_195,
}


@dataclass(frozen=True)
class ConstraintDecision:
    subject: str
    signal: str
    action: str
    reason: str


def canonical_subject(folder_name: str) -> str:
    if folder_name in {"f14_a", "f14_b"}:
        return "f14"
    return folder_name


def row_limits_for_subject(subject: str) -> dict[str, int]:
    if subject != "S02":
        return {}
    # Constraint rows count file rows, including the start-time and sampling-rate rows.
    return {signal: max(row - 2, 0) for signal, row in S02_DUPLICATE_START_ROWS.items()}


def unreliable_signals(subject: str) -> set[str]:
    if subject == "S02":
        return {"HR", "IBI"}
    if subject == "f07":
        return {"BVP", "HR", "IBI", "TEMP"}
    return set()


def excluded_subjects(full_signal_model: bool = True) -> set[str]:
    return {"f07"} if full_signal_model else set()


def build_quality_report_rows(stress_dir: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for subject in sorted({canonical_subject(path.name) for path in stress_dir.iterdir() if path.is_dir()}):
        if subject == "S02":
            for signal, row in S02_DUPLICATE_START_ROWS.items():
                rows.append(
                    {
                        "subject": subject,
                        "scope": signal,
                        "action": "trim_signal",
                        "reason": f"duplicated raw values start at file row {row}",
                    }
                )
            rows.append(
                {
                    "subject": subject,
                    "scope": "HR,IBI",
                    "action": "drop_signal_features",
                    "reason": "duplicate boundary unclear for Empatica-derived HR and IBI",
                }
            )
        if subject == "f07":
            rows.append(
                {
                    "subject": subject,
                    "scope": "session",
                    "action": "exclude_full_signal_model",
                    "reason": "only EDA and ACC are valid because the wristband dock covered PPG and temperature sensors",
                }
            )
        if subject == "f14":
            rows.append(
                {
                    "subject": subject,
                    "scope": "session",
                    "action": "merge_split_session",
                    "reason": "baseline is in f14_a and remaining protocol is in f14_b",
                }
            )
    return rows


def write_quality_report(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
