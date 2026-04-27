from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from stress_pipeline.features import features_for_segment
from stress_pipeline.io import Session, read_session, subject_sort_key
from stress_pipeline.segments import LabeledSegment


EXAM_GRADE_DENOMINATORS = {
    "Midterm 1": 100.0,
    "Midterm 2": 100.0,
    "Final": 200.0,
}


def canonical_exam_subject(subject: str) -> str:
    digits = "".join(ch for ch in str(subject) if ch.isdigit())
    return f"S{int(digits):02d}" if digits else str(subject)


def data_subject_folder(subject: str) -> str:
    digits = "".join(ch for ch in str(subject) if ch.isdigit())
    return f"S{int(digits)}" if digits else str(subject)


def load_exam_grades(exam_root: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    current_exam: str | None = None
    for raw_line in (exam_root / "StudentGrades.txt").read_text(encoding="cp1252").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("GRADES - "):
            label = line.removeprefix("GRADES - ").strip()
            current_exam = "Final" if label.startswith("FINAL") else label.title()
            continue
        if current_exam is None or line.startswith("-"):
            continue
        match = re.match(r"^(S\d+)\s+[–-]\s+(\d+(?:\.\d+)?)$", line)
        if match is None:
            continue
        subject = canonical_exam_subject(match.group(1))
        raw_grade = float(match.group(2))
        denominator = EXAM_GRADE_DENOMINATORS[current_exam]
        rows.append(
            {
                "subject": subject,
                "exam": current_exam,
                "grade_raw": raw_grade,
                "grade_denominator": denominator,
                "grade_percent": raw_grade / denominator * 100.0,
            }
        )
    grades = pd.DataFrame(rows)
    if grades.empty:
        raise ValueError(f"No exam grades could be parsed from {exam_root / 'StudentGrades.txt'}.")
    return grades


def _session_end_seconds(session: Session) -> float:
    ends = [float(signal.time_seconds[-1]) for signal in session.signals.values() if len(signal.time_seconds)]
    return max(ends) if ends else 0.0


def _exam_session_paths(exam_root: Path) -> list[tuple[str, str, Path]]:
    data_root = exam_root / "Data"
    sessions: list[tuple[str, str, Path]] = []
    for subject_path in sorted([path for path in data_root.iterdir() if path.is_dir()], key=subject_sort_key):
        subject = canonical_exam_subject(subject_path.name)
        for exam in ["Midterm 1", "Midterm 2", "Final"]:
            session_path = subject_path / exam
            if session_path.is_dir():
                sessions.append((subject, exam, session_path))
    return sessions


def build_exam_feature_table(
    exam_root: Path,
    window_seconds: float = 60.0,
    overlap: float = 0.5,
    eda_motion_cleaning: bool = True,
    eda_motion_subwindow_seconds: float = 5.0,
    eda_motion_cutoff_mad: float = 1.5,
    eda_min_clean_fraction: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_rows: list[dict[str, object]] = []
    report_rows: list[dict[str, object]] = []
    for subject, exam, session_path in _exam_session_paths(exam_root):
        session = read_session(session_path, subject=subject)
        end_seconds = _session_end_seconds(session)
        if end_seconds <= 0:
            report_rows.append(
                {
                    "subject": subject,
                    "exam": exam,
                    "window_start": "",
                    "action": "drop_exam",
                    "reason": "non-positive recording duration",
                }
            )
            continue
        segment = LabeledSegment(
            subject=subject,
            protocol="EXAM",
            stage=exam,
            stress_score=np.nan,
            session=session,
            start_seconds=0.0,
            end_seconds=end_seconds,
            dropped_signals=set(),
        )
        rows, segment_report = features_for_segment(
            segment,
            window_seconds=window_seconds,
            overlap=overlap,
            eda_motion_cleaning=eda_motion_cleaning,
            eda_motion_subwindow_seconds=eda_motion_subwindow_seconds,
            eda_motion_cutoff_mad=eda_motion_cutoff_mad,
            eda_min_clean_fraction=eda_min_clean_fraction,
        )
        for row in rows:
            row["exam"] = exam
            row["session_path"] = str(session_path)
        for row in segment_report:
            row["exam"] = exam
        feature_rows.extend(rows)
        report_rows.extend(segment_report)

    features = pd.DataFrame(feature_rows)
    report = pd.DataFrame(report_rows)
    return features, report
