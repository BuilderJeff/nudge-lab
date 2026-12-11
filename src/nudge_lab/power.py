"""Power and minimum detectable effects, by formula and by simulation.

The formulas cover a single proportion or mean. The simulation runs the full
synthetic generator, so it includes covariate effects and individual differences in
churn that a formula would ignore. Everything is serial and small by design.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

from .outcomes import OutcomeSpec, outcomes_from_matrix
from .synth import SynthParams, draw_covariates, potential_counts

OUTCOMES = ("active_d14", "active_d28", "sessions_per_week")


def power_two_proportions(p_control: float, p_treat: float, n_per_arm: int, alpha: float = 0.05) -> float:
    """Approximate power of a two-sided two-sample z-test for proportions."""
    if p_control == p_treat:
        return alpha
    pbar = (p_control + p_treat) / 2
    se0 = np.sqrt(2 * pbar * (1 - pbar) / n_per_arm)
    se1 = np.sqrt(p_control * (1 - p_control) / n_per_arm + p_treat * (1 - p_treat) / n_per_arm)
    z = stats.norm.ppf(1 - alpha / 2)
    shift = abs(p_treat - p_control)
    return float(stats.norm.sf((z * se0 - shift) / se1) + stats.norm.cdf((-z * se0 - shift) / se1))


def mde_proportion(
    p_control: float, n_per_arm: int, alpha: float = 0.05, power: float = 0.80
) -> float:
    """Smallest increase over ``p_control`` that a two-sided z-test detects with the given power."""
    upper = 1 - p_control - 1e-9
    if power_two_proportions(p_control, p_control + upper, n_per_arm, alpha) < power:
        raise ValueError("no increase is detectable at this sample size")
    return float(
        brentq(lambda d: power_two_proportions(p_control, p_control + d, n_per_arm, alpha) - power, 1e-9, upper)
    )


def mde_mean(sd: float, n_per_arm: int, alpha: float = 0.05, power: float = 0.80) -> float:
    """Smallest difference in means detectable with a two-sided z-test and a common sd."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(z * sd * np.sqrt(2 / n_per_arm))


@dataclass(frozen=True)
class PowerResult:
    """Simulated rejection rates and the average estimated and true effects."""

    n_per_arm: int
    n_sims: int
    alpha: float
    power: dict[str, float]
    mean_estimate: dict[str, float]
    mean_truth: dict[str, float]
    mean_control: dict[str, float]

    def mc_se(self, outcome: str) -> float:
        """Monte Carlo standard error of a simulated power value."""
        p = self.power[outcome]
        return float(np.sqrt(p * (1 - p) / self.n_sims))


def simulate_power(
    params: SynthParams,
    n_per_arm: int,
    n_sims: int = 200,
    alpha: float = 0.05,
    seed: int = 0,
    outcomes: Sequence[str] = OUTCOMES,
) -> PowerResult:
    """Estimate power by repeating the experiment on freshly simulated cohorts.

    Each replication simulates 2 * n_per_arm students, assigns exactly half to each
    arm at random, and applies an unadjusted test: a pooled z-test for the persistence
    outcomes and Welch's t-test for sessions per week.
    """
    params = replace(params, n=2 * n_per_arm)
    spec = OutcomeSpec(follow_up_days=params.follow_up_days)
    rng = np.random.default_rng([seed, 7])
    rejects = {o: 0 for o in outcomes}
    est = {o: [] for o in outcomes}
    tru = {o: [] for o in outcomes}
    ctl = {o: [] for o in outcomes}
    z_crit = stats.norm.ppf(1 - alpha / 2)

    for _ in range(n_sims):
        cov = draw_covariates(params.n, rng)
        c0, c1 = potential_counts(cov, params, rng)
        treated = np.zeros(params.n, dtype=bool)
        treated[rng.permutation(params.n)[:n_per_arm]] = True
        o0, o1 = outcomes_from_matrix(c0, spec), outcomes_from_matrix(c1, spec)
        for name in outcomes:
            y = np.where(treated, o1[name], o0[name])
            yt, yc = y[treated], y[~treated]
            diff = yt.mean() - yc.mean()
            if name.startswith("active_"):
                pbar = y.mean()
                se = np.sqrt(2 * pbar * (1 - pbar) / n_per_arm)
                reject = se > 0 and abs(diff / se) > z_crit
            else:
                reject = stats.ttest_ind(yt, yc, equal_var=False).pvalue < alpha
            rejects[name] += int(reject)
            est[name].append(diff)
            tru[name].append((o1[name] - o0[name]).mean())
            ctl[name].append(yc.mean())

    return PowerResult(
        n_per_arm=n_per_arm,
        n_sims=n_sims,
        alpha=alpha,
        power={o: rejects[o] / n_sims for o in outcomes},
        mean_estimate={o: float(np.mean(est[o])) for o in outcomes},
        mean_truth={o: float(np.mean(tru[o])) for o in outcomes},
        mean_control={o: float(np.mean(ctl[o])) for o in outcomes},
    )


def power_curve(
    params: SynthParams,
    n_per_arm: int,
    hazard_ratios: Sequence[float],
    n_sims: int = 100,
    alpha: float = 0.05,
    seed: int = 0,
) -> pd.DataFrame:
    """Simulated power across a grid of hazard ratios, with common random numbers.

    The same seed is reused at every grid point, so differences between rows come from
    the effect size and the curve is smooth.
    """
    rows = []
    for hr in hazard_ratios:
        res = simulate_power(replace(params, hazard_ratio=hr), n_per_arm, n_sims, alpha, seed)
        row = {"hazard_ratio": hr}
        for o in res.power:
            row[f"true_diff_{o}"] = res.mean_truth[o]
            row[f"power_{o}"] = res.power[o]
        rows.append(row)
    return pd.DataFrame(rows)


def mde_from_curve(curve: pd.DataFrame, outcome: str, target_power: float = 0.80) -> float | None:
    """Smallest true difference in ``outcome`` whose simulated power reaches the target.

    Interpolates linearly between grid points. Returns None if the grid never reaches
    the target.
    """
    d = curve[f"true_diff_{outcome}"].abs().to_numpy()
    p = curve[f"power_{outcome}"].to_numpy()
    order = np.argsort(d)
    d, p = d[order], p[order]
    hit = np.nonzero(p >= target_power)[0]
    if len(hit) == 0:
        return None
    k = hit[0]
    if k == 0:
        return float(d[0])
    frac = (target_power - p[k - 1]) / (p[k] - p[k - 1])
    return float(d[k - 1] + frac * (d[k] - d[k - 1]))
