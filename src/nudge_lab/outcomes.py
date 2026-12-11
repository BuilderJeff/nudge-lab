"""Turn session logs into one row of outcomes per student.

All outcomes come from a students-by-days matrix of session counts, so the same code
serves real logs (through ``sessions_to_matrix``) and the simulator.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import OutcomeConfig


@dataclass(frozen=True)
class OutcomeSpec:
    """Definitions that turn raw sessions into outcomes.

    A student counts as active at day t if they have at least one session in the
    window [t, t + active_window_days). A student lapses once ``lapse_gap_days`` pass
    with no session. The lapse time is the last day they were seen. Students who have
    not lapsed by the end of follow-up are censored at their last session day.
    """

    follow_up_days: int = 56
    persistence_days: tuple[int, ...] = (14, 28)
    active_window_days: int = 7
    lapse_gap_days: int = 7
    rate_window_days: int = 28

    @classmethod
    def from_config(cls, cfg: OutcomeConfig) -> "OutcomeSpec":
        return cls(
            follow_up_days=cfg.follow_up_days,
            persistence_days=tuple(cfg.persistence_days),
            active_window_days=cfg.active_window_days,
            lapse_gap_days=cfg.lapse_gap_days,
            rate_window_days=cfg.rate_window_days,
        )


def sessions_to_matrix(
    sessions: pd.DataFrame,
    student_ids: pd.Series,
    follow_up_days: int,
    id_col: str = "student_id",
    day_col: str = "day",
) -> np.ndarray:
    """Count sessions per student per day. Rows follow the order of ``student_ids``."""
    row_of = pd.Series(np.arange(len(student_ids)), index=student_ids.to_numpy())
    rows = row_of.reindex(sessions[id_col].to_numpy())
    if rows.isna().any():
        raise ValueError("sessions contain student ids that are not in the student table")
    days = sessions[day_col].to_numpy()
    if (days < 0).any() or (days >= follow_up_days).any():
        raise ValueError(f"session days must lie in [0, {follow_up_days})")
    mat = np.zeros((len(student_ids), follow_up_days), dtype=np.int32)
    np.add.at(mat, (rows.to_numpy().astype(int), days.astype(int)), 1)
    return mat


def outcomes_from_matrix(counts: np.ndarray, spec: OutcomeSpec) -> pd.DataFrame:
    """Compute outcomes from a students-by-days matrix of session counts."""
    n, horizon = counts.shape
    if horizon != spec.follow_up_days:
        raise ValueError("matrix width does not match follow_up_days")
    seen = counts > 0
    out: dict[str, np.ndarray] = {}

    for t in spec.persistence_days:
        out[f"active_d{t}"] = seen[:, t : t + spec.active_window_days].any(axis=1).astype(float)

    weeks = spec.rate_window_days / 7
    out["sessions_per_week"] = counts[:, : spec.rate_window_days].sum(axis=1) / weeks

    days = np.arange(horizon)
    last_seen = np.maximum.accumulate(np.where(seen, days[None, :], 0), axis=1)
    lapsed = (days[None, :] - last_seen) > spec.lapse_gap_days
    has_lapse = lapsed.any(axis=1)
    first_lapse_day = lapsed.argmax(axis=1)
    rows = np.arange(n)
    out["time_to_lapse"] = np.where(has_lapse, last_seen[rows, first_lapse_day], last_seen[:, -1]).astype(float)
    out["lapsed"] = has_lapse.astype(int)
    out["n_sessions"] = counts.sum(axis=1)
    return pd.DataFrame(out)


def build_outcomes(
    students: pd.DataFrame,
    sessions: pd.DataFrame,
    spec: OutcomeSpec,
    id_col: str = "student_id",
) -> pd.DataFrame:
    """Return the student table with outcome columns appended."""
    mat = sessions_to_matrix(sessions, students[id_col], spec.follow_up_days, id_col=id_col)
    outcomes = outcomes_from_matrix(mat, spec)
    return pd.concat([students.reset_index(drop=True), outcomes], axis=1)
