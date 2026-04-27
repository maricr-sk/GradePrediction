from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_stress_labels(wearable_root: Path) -> pd.DataFrame:
    """Return one row per subject and self-reported protocol stage."""
    frames: list[pd.DataFrame] = []
    for protocol, filename in [("V1", "Stress_Level_v1.csv"), ("V2", "Stress_Level_v2.csv")]:
        path = wearable_root / filename
        wide = pd.read_csv(path, index_col=0)
        long = (
            wide.reset_index(names="subject")
            .melt(id_vars="subject", var_name="stage", value_name="stress_score")
            .dropna(subset=["stress_score"])
        )
        long["protocol"] = protocol
        long["stress_score"] = pd.to_numeric(long["stress_score"], errors="coerce")
        frames.append(long.dropna(subset=["stress_score"]))
    return pd.concat(frames, ignore_index=True)


def fixed_stress_bins(scores: pd.Series) -> pd.Series:
    labels = ["low", "medium", "high"]
    return pd.cut(scores, bins=[-float("inf"), 3.0, 6.0, float("inf")], labels=labels, right=True).astype(str)


class StressQuantileBinner:
    """Fold-local tertile binner for numeric self-report stress scores."""

    def __init__(self) -> None:
        self.edges_: tuple[float, float] | None = None

    def fit(self, scores: pd.Series) -> "StressQuantileBinner":
        q1, q2 = scores.quantile([1 / 3, 2 / 3]).to_numpy(dtype=float)
        if q1 == q2:
            unique = sorted(scores.unique())
            if len(unique) >= 3:
                q1, q2 = unique[len(unique) // 3], unique[(2 * len(unique)) // 3]
            else:
                q1, q2 = float(scores.min()), float(scores.max())
        self.edges_ = (float(q1), float(q2))
        return self

    def transform(self, scores: pd.Series) -> pd.Series:
        if self.edges_ is None:
            raise ValueError("StressQuantileBinner must be fit before transform.")
        q1, q2 = self.edges_
        return pd.cut(
            scores,
            bins=[-float("inf"), q1, q2, float("inf")],
            labels=["low", "medium", "high"],
            right=True,
            include_lowest=True,
        ).astype(str)

    def fit_transform(self, scores: pd.Series) -> pd.Series:
        return self.fit(scores).transform(scores)


def apply_binning(scores: pd.Series, mode: str) -> pd.Series:
    if mode == "fixed":
        return fixed_stress_bins(scores)
    if mode == "quantile":
        return StressQuantileBinner().fit_transform(scores)
    raise ValueError(f"Unknown binning mode: {mode}")
