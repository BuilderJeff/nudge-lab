"""The pre-registered analysis as a single function."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .analysis import (
    CoxResult,
    ITTResult,
    LogRankResult,
    cox_hazard_ratio,
    holm_adjust,
    itt_effect,
    kaplan_meier,
    logrank_test,
)
from .config import Config
from .outcomes import OutcomeSpec, build_outcomes
from .randomize import balance_table
from .synth import is_synthetic

BASELINE_COLS = ("grade_band", "prior_use", "platform")


@dataclass
class AnalysisResults:
    data: pd.DataFrame
    primary: ITTResult
    secondary: list[ITTResult]
    secondary_holm_p: list[float]
    km: dict[str, pd.DataFrame]
    logrank: LogRankResult
    cox: CoxResult | None
    balance: pd.DataFrame
    synthetic: bool


def run_preregistered_analysis(
    cfg: Config, students: pd.DataFrame, sessions: pd.DataFrame
) -> AnalysisResults:
    """Run exactly the analysis the pre-registration promises.

    ``students`` needs ``student_id``, ``arm`` and the strata columns. ``sessions``
    needs ``student_id`` and ``day``.
    """
    o, d = cfg.outcomes, cfg.design
    data = build_outcomes(students, sessions, OutcomeSpec.from_config(o))
    kw = dict(control=cfg.control, treatment=cfg.treatment, strata_cols=d.strata, alpha=d.alpha)

    primary = itt_effect(data, o.primary, **kw)
    sec_names = [s for s in o.secondary if s != "time_to_lapse"]
    secondary = [itt_effect(data, name, **kw) for name in sec_names]
    holm = holm_adjust([r.p_value for r in secondary]) if secondary else []

    km = {
        arm: kaplan_meier(g["time_to_lapse"], g["lapsed"], alpha=d.alpha)
        for arm, g in data.groupby("arm", observed=True)
    }
    treated = (data["arm"] == cfg.treatment).to_numpy()
    lr = logrank_test(data["time_to_lapse"], data["lapsed"], treated)
    cox = cox_hazard_ratio(data, cfg.treatment, strata_cols=d.strata)

    covs = [c for c in BASELINE_COLS if c in data.columns]
    balance = balance_table(data, covs, cfg.control, cfg.treatment)
    return AnalysisResults(data, primary, secondary, holm, km, lr, cox, balance, is_synthetic(students))
