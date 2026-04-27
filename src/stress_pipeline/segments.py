from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from stress_pipeline.constraints import canonical_subject, excluded_subjects, row_limits_for_subject, unreliable_signals
from stress_pipeline.io import Session, read_session, subject_sort_key
from stress_pipeline.labels import load_stress_labels


STAGE_INTERVALS = {
    "V1": {
        "Baseline": (1, 2),
        "Stroop": (3, 4),
        "First Rest": (4, 5),
        "TMCT": (5, 6),
        "Second Rest": (6, 7),
        "Real Opinion": (7, 8),
        "Opposite Opinion": (9, 10),
        "Subtract": (11, 12),
    },
    "V2": {
        "Baseline": (1, 2),
        "TMCT": (2, 3),
        "First Rest": (3, 4),
        "Real Opinion": (4, 5),
        "Opposite Opinion": (6, 7),
        "Second Rest": (7, 8),
        "Subtract": (8, 9),
    },
}


@dataclass(frozen=True)
class LabeledSegment:
    subject: str
    protocol: str
    stage: str
    stress_score: float
    session: Session
    start_seconds: float
    end_seconds: float
    dropped_signals: set[str]


def _protocol_for_subject(subject: str) -> str:
    return "V1" if subject.startswith("S") else "V2"


def _session_folders(stress_dir: Path) -> list[Path]:
    return sorted([path for path in stress_dir.iterdir() if path.is_dir()], key=subject_sort_key)


def load_stress_sessions(stress_dir: Path, full_signal_model: bool = True) -> tuple[dict[str, list[Session]], list[dict[str, object]]]:
    sessions: dict[str, list[Session]] = {}
    report_rows: list[dict[str, object]] = []
    excluded = excluded_subjects(full_signal_model)

    for folder in _session_folders(stress_dir):
        subject = canonical_subject(folder.name)
        if subject in excluded:
            report_rows.append(
                {
                    "subject": subject,
                    "stage": "",
                    "window_start": "",
                    "action": "drop_session",
                    "reason": "excluded from full-signal model by data_constraints.txt",
                }
            )
            continue
        session = read_session(folder, subject=subject, row_limits=row_limits_for_subject(subject))
        sessions.setdefault(subject, []).append(session)
    return sessions, report_rows


def _select_session_for_stage(subject: str, stage: str, candidates: list[Session]) -> Session | None:
    if subject == "f14":
        target = "f14_a" if stage == "Baseline" else "f14_b"
        for session in candidates:
            if session.path.name == target:
                return session
    return candidates[0] if candidates else None


def _session_end_seconds(session: Session) -> float:
    ends = [float(signal.time_seconds[-1]) for signal in session.signals.values() if len(signal.time_seconds)]
    return max(ends) if ends else 0.0


def build_labeled_segments(wearable_root: Path, full_signal_model: bool = True) -> tuple[list[LabeledSegment], list[dict[str, object]]]:
    stress_dir = wearable_root / "Wearable_Dataset" / "STRESS"
    labels = load_stress_labels(wearable_root)
    sessions, report_rows = load_stress_sessions(stress_dir, full_signal_model=full_signal_model)
    segments: list[LabeledSegment] = []

    for row in labels.itertuples(index=False):
        subject = str(row.subject)
        protocol = str(row.protocol)
        stage = str(row.stage)
        if subject not in sessions:
            continue
        session = _select_session_for_stage(subject, stage, sessions[subject])
        if session is None:
            continue
        tags = [0.0] + session.tags_seconds
        interval = STAGE_INTERVALS.get(protocol, {}).get(stage)
        if interval is None:
            continue
        start_idx, end_idx = interval
        if end_idx >= len(tags):
            if subject == "f14" and stage == "Baseline" and session.path.name == "f14_a":
                start_seconds = 0.0
                end_seconds = _session_end_seconds(session)
            else:
                report_rows.append(
                    {
                        "subject": subject,
                        "stage": stage,
                        "window_start": "",
                        "action": "drop_stage",
                        "reason": f"not enough tags for {protocol} interval {interval}",
                    }
                )
                continue
        else:
            start_seconds = float(tags[start_idx])
            end_seconds = float(tags[end_idx])
        if end_seconds <= start_seconds:
            report_rows.append(
                {
                    "subject": subject,
                    "stage": stage,
                    "window_start": "",
                    "action": "drop_stage",
                    "reason": "non-positive stage duration",
                }
            )
            continue
        segments.append(
            LabeledSegment(
                subject=subject,
                protocol=protocol,
                stage=stage,
                stress_score=float(row.stress_score),
                session=session,
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                dropped_signals=unreliable_signals(subject),
            )
        )
    return segments, report_rows
