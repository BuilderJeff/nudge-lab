"""Intent-to-treat estimates, Kaplan-Meier curves, a log-rank test and a Cox model.

The Kaplan-Meier estimator and the log-rank test are implemented directly so the
package works with only numpy and scipy. The Cox model uses lifelines when it is
installed and is skipped with a clear message when it is not.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class ITTResult:
    """Difference in means between assigned arms, with a normal-approximation interval."""

    outcome: str
    estimate: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    mean_control: float
    mean_treatment: float
    n_control: int
    n_treatment: int
    stratified: bool


def itt_effect(
    df: pd.DataFrame,
    outcome: str,
    control: str,
    treatment: str,
    arm_col: str = "arm",
    strata_cols: Sequence[str] = (),
    alpha: float = 0.05,
) -> ITTResult:
    """Intent-to-treat effect of assignment on an outcome.

    Everyone is analyzed in the arm they were assigned to, whether or not they ever
    saw the treatment. Without strata the estimate is a simple difference in means
    with an unequal-variance standard error. With strata the estimate is a weighted
    average of within-stratum differences, with weights proportional to stratum size,
    which matches the blocked design.
    """
    d = df[df[arm_col].isin([control, treatment])]
    groups = [((), d)] if not strata_cols else list(d.groupby(list(strata_cols), observed=True))
    total = len(d)
    est = var = 0.0
    for _, g in groups:
        yt = g.loc[g[arm_col] == treatment, outcome].to_numpy(float)
        yc = g.loc[g[arm_col] == control, outcome].to_numpy(float)
        if len(yt) < 2 or len(yc) < 2:
            raise ValueError("every stratum needs at least two units in each arm, coarsen the strata")
        w = len(g) / total
        est += w * (yt.mean() - yc.mean())
        var += w**2 * (yt.var(ddof=1) / len(yt) + yc.var(ddof=1) / len(yc))
    se = float(np.sqrt(var))
    z = stats.norm.ppf(1 - alpha / 2)
    p = float(2 * stats.norm.sf(abs(est / se))) if se > 0 else float("nan")
    t_mask, c_mask = d[arm_col] == treatment, d[arm_col] == control
    return ITTResult(
        outcome=outcome,
        estimate=float(est),
        se=se,
        ci_low=float(est - z * se),
        ci_high=float(est + z * se),
        p_value=p,
        mean_control=float(d.loc[c_mask, outcome].mean()),
        mean_treatment=float(d.loc[t_mask, outcome].mean()),
        n_control=int(c_mask.sum()),
        n_treatment=int(t_mask.sum()),
        stratified=bool(strata_cols),
    )


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjustment for a family of p-values."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def kaplan_meier(durations: Sequence[float], events: Sequence[int], alpha: float = 0.05) -> pd.DataFrame:
    """Kaplan-Meier survival estimate with log-log Greenwood confidence limits.

    Returns one row per distinct event time, plus a row at time 0.
    """
    t = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=int)
    times = np.unique(t[e == 1])
    surv, lo, hi, at_risk, deaths = [1.0], [1.0], [1.0], [len(t)], [0]
    s, green = 1.0, 0.0
    z = stats.norm.ppf(1 - alpha / 2)
    for time in times:
        n_i = int((t >= time).sum())
        d_i = int(((t == time) & (e == 1)).sum())
        s *= 1 - d_i / n_i
        if n_i > d_i:
            green += d_i / (n_i * (n_i - d_i))
        if 0 < s < 1 and green > 0:
            se_ll = np.sqrt(green) / abs(np.log(s))
            low, high = s ** np.exp(z * se_ll), s ** np.exp(-z * se_ll)
        else:
            low = high = s
        surv.append(s)
        lo.append(low)
        hi.append(high)
        at_risk.append(n_i)
        deaths.append(d_i)
    return pd.DataFrame(
        {"time": np.concatenate([[0.0], times]), "n_at_risk": at_risk, "n_events": deaths,
         "survival": surv, "ci_low": lo, "ci_high": hi}
    )


def survival_at(km: pd.DataFrame, time: float) -> float:
    """Read the step-function estimate at ``time``."""
    return float(km.loc[km["time"] <= time, "survival"].iloc[-1])


@dataclass(frozen=True)
class LogRankResult:
    statistic: float
    p_value: float
    observed_treatment: float
    expected_treatment: float


def logrank_test(
    durations: Sequence[float], events: Sequence[int], is_treated: Sequence[bool]
) -> LogRankResult:
    """Two-sample log-rank test (Mantel-Haenszel form, chi-square with 1 df)."""
    t = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=int)
    g = np.asarray(is_treated, dtype=bool)
    obs = exp = var = 0.0
    for time in np.unique(t[e == 1]):
        at_risk = t >= time
        n, n1 = at_risk.sum(), (at_risk & g).sum()
        died = (t == time) & (e == 1)
        d, d1 = died.sum(), (died & g).sum()
        obs += d1
        exp += d * n1 / n
        if n > 1:
            var += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    stat = float((obs - exp) ** 2 / var) if var > 0 else float("nan")
    return LogRankResult(stat, float(stats.chi2.sf(stat, 1)), float(obs), float(exp))


@dataclass(frozen=True)
class CoxResult:
    hazard_ratio: float
    ci_low: float
    ci_high: float
    p_value: float
    stratified_by: tuple[str, ...]


def cox_hazard_ratio(
    df: pd.DataFrame,
    treatment: str,
    arm_col: str = "arm",
    duration_col: str = "time_to_lapse",
    event_col: str = "lapsed",
    strata_cols: Sequence[str] = (),
) -> CoxResult | None:
    """Cox proportional-hazards hazard ratio for assignment, or None without lifelines.

    A hazard ratio below 1 means the treated arm lapses more slowly. Baseline hazards
    are allowed to differ across the randomization strata.
    """
    try:
        from lifelines import CoxPHFitter
    except ImportError:
        return None
    data = pd.DataFrame(
        {
            "treated": (df[arm_col] == treatment).astype(float),
            duration_col: df[duration_col],
            event_col: df[event_col],
        }
    )
    for col in strata_cols:
        data[col] = df[col].astype(str)
    cph = CoxPHFitter()
    cph.fit(data, duration_col=duration_col, event_col=event_col, strata=list(strata_cols) or None)
    row = cph.summary.loc["treated"]
    return CoxResult(
        hazard_ratio=float(row["exp(coef)"]),
        ci_low=float(row["exp(coef) lower 95%"]),
        ci_high=float(row["exp(coef) upper 95%"]),
        p_value=float(row["p"]),
        stratified_by=tuple(strata_cols),
    )
