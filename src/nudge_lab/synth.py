"""Synthetic session logs for a "progress display shown vs not shown" experiment.

SYNTHETIC DATA. Nothing here describes real students or any real product. The
baseline rates and covariate effects are round numbers chosen so the logs look
plausible, and they are not estimates from any company's data. Every table produced
here carries a ``data_source`` column set to ``SYNTHETIC``.

The generator builds both potential outcomes for each student from shared random
numbers, then reveals the one that matches the assigned arm. That gives tests an exact
finite-sample truth to compare estimators against.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .outcomes import OutcomeSpec, outcomes_from_matrix
from .randomize import assign_blocked

SYNTHETIC_LABEL = "SYNTHETIC DATA"
SOURCE_VALUE = "SYNTHETIC"

GRADE_BANDS = (("middle", 0.25), ("early_high", 0.40), ("late_high", 0.35))
PRIOR_USE = (("low", 0.30), ("mid", 0.40), ("high", 0.30))
PLATFORMS = (("ios", 0.35), ("android", 0.35), ("web", 0.30))

# Effects on the log of the daily churn hazard and on the daily session probability.
_LOG_HAZARD = {
    "prior_use": {"low": 0.30, "mid": 0.0, "high": -0.35},
    "grade_band": {"middle": -0.10, "early_high": 0.0, "late_high": 0.15},
    "platform": {"ios": 0.0, "android": 0.0, "web": 0.10},
}
_SESSION_MULT = {"low": 0.80, "mid": 1.00, "high": 1.25}


@dataclass(frozen=True)
class SynthParams:
    """Knobs of the generator. ``hazard_ratio`` below 1 means the display slows churn."""

    n: int = 2000
    follow_up_days: int = 56
    baseline_daily_churn: float = 0.035
    hazard_ratio: float = 0.85
    session_prob_active: float = 0.45
    session_rate_ratio: float = 1.05
    extra_sessions_mean: float = 0.25
    frailty_sd: float = 0.5


@dataclass
class SyntheticExperiment:
    """Output of :func:`generate_experiment`."""

    students: pd.DataFrame
    sessions: pd.DataFrame
    audit: dict[str, Any]
    truth: dict[str, float]
    params: SynthParams
    label: str = SYNTHETIC_LABEL
    potential: dict[str, np.ndarray] = field(repr=False, default_factory=dict)


def draw_covariates(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Baseline covariates known at sign-up."""
    def pick(options: Sequence[tuple[str, float]]) -> np.ndarray:
        names, probs = zip(*options)
        return rng.choice(names, size=n, p=probs)

    return pd.DataFrame(
        {
            "student_id": [f"S{i:05d}" for i in range(n)],
            "grade_band": pick(GRADE_BANDS),
            "prior_use": pick(PRIOR_USE),
            "platform": pick(PLATFORMS),
        }
    )


def potential_counts(
    covariates: pd.DataFrame, params: SynthParams, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Session counts per student per day under control and under treatment.

    Churn times use inverse-transform sampling from one uniform draw, so the treated
    churn time is the control churn time divided by the hazard ratio. Daily session
    indicators share one uniform matrix, so treatment can only add sessions.
    """
    n, horizon = len(covariates), params.follow_up_days
    log_h = np.zeros(n)
    for col, effects in _LOG_HAZARD.items():
        log_h += covariates[col].map(effects).to_numpy()
    frailty = np.exp(rng.normal(-params.frailty_sd**2 / 2, params.frailty_sd, n))
    hazard = params.baseline_daily_churn * np.exp(log_h) * frailty

    churn0 = -np.log(rng.random(n)) / hazard
    churn1 = churn0 / params.hazard_ratio

    p0 = np.clip(params.session_prob_active * covariates["prior_use"].map(_SESSION_MULT).to_numpy(), 0, 0.95)
    p1 = np.clip(p0 * params.session_rate_ratio, 0, 0.95)
    u = rng.random((n, horizon))
    extra = rng.poisson(params.extra_sessions_mean, (n, horizon))
    days = np.arange(horizon)[None, :]

    def counts(churn: np.ndarray, p: np.ndarray) -> np.ndarray:
        active = (days < churn[:, None]) & (u < p[:, None])
        active[:, 0] = True
        return (active * (1 + extra)).astype(np.int32)

    return counts(churn0, p0), counts(churn1, p1)


def counts_to_sessions(
    student_ids: Sequence[str], counts: np.ndarray, rng: np.random.Generator
) -> pd.DataFrame:
    """Expand a count matrix into one row per session with a made-up duration."""
    rows, days = np.nonzero(counts)
    reps = counts[rows, days]
    rows, days = np.repeat(rows, reps), np.repeat(days, reps)
    ids = np.asarray(student_ids)[rows]
    duration = np.round(rng.lognormal(mean=np.log(12), sigma=0.5, size=len(rows)), 1)
    return pd.DataFrame(
        {"student_id": ids, "day": days, "duration_min": duration, "data_source": SOURCE_VALUE}
    )


def generate_experiment(
    params: SynthParams,
    seed: int,
    arms: Sequence[str] = ("control", "progress_display"),
    strata_cols: Sequence[str] = ("grade_band", "prior_use"),
    block_size: int = 4,
) -> SyntheticExperiment:
    """Simulate students, randomize them in blocks, and reveal the assigned outcomes.

    ``truth`` holds the finite-sample average treatment effects computed from both
    potential outcomes, so an estimator can be checked against the exact answer.
    """
    data_rng = np.random.default_rng([seed, 1])
    cov = draw_covariates(params.n, data_rng)
    c0, c1 = potential_counts(cov, params, data_rng)

    students, audit = assign_blocked(
        cov, seed=seed, arms=arms, strata_cols=strata_cols, block_size=block_size
    )
    assert (students["student_id"].to_numpy() == cov["student_id"].to_numpy()).all()
    treated = (students["arm"] == arms[1]).to_numpy()
    observed = np.where(treated[:, None], c1, c0)

    spec = OutcomeSpec(follow_up_days=params.follow_up_days)
    o0, o1 = outcomes_from_matrix(c0, spec), outcomes_from_matrix(c1, spec)
    truth = {
        "hazard_ratio": params.hazard_ratio,
        "session_rate_ratio": params.session_rate_ratio,
        **{f"ate_{c}": float((o1[c] - o0[c]).mean()) for c in o0.columns if c.startswith(("active_", "sessions_"))},
    }
    students = students.assign(data_source=SOURCE_VALUE)
    sessions = counts_to_sessions(students["student_id"], observed, np.random.default_rng([seed, 2]))
    return SyntheticExperiment(
        students=students,
        sessions=sessions,
        audit=audit,
        truth=truth,
        params=params,
        potential={"control": c0, "treatment": c1},
    )


def is_synthetic(df: pd.DataFrame) -> bool:
    """True if a table carries the SYNTHETIC marker column."""
    return "data_source" in df.columns and bool((df["data_source"] == SOURCE_VALUE).all())
