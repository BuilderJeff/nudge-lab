import pytest

import nudge_lab as nl
from nudge_lab.power import (
    mde_from_curve,
    power_curve,
    power_two_proportions,
    simulate_power,
)


def test_mde_proportion_matches_textbook_value():
    # (1.96 + 0.8416) * sqrt(2 * .4 * .6 / 1000) is about 0.0614
    mde = nl.mde_proportion(0.40, 1000)
    assert mde == pytest.approx(0.0614, abs=0.002)
    assert power_two_proportions(0.40, 0.40 + mde, 1000) == pytest.approx(0.80, abs=1e-6)


def test_mde_mean_matches_formula():
    assert nl.mde_mean(2.5, 1200) == pytest.approx(2.8016 * 2.5 * (2 / 1200) ** 0.5, rel=1e-3)


def test_simulation_has_nominal_size_under_the_null():
    params = nl.SynthParams(hazard_ratio=1.0, session_rate_ratio=1.0)
    res = simulate_power(params, n_per_arm=400, n_sims=150, seed=1)
    for outcome, rate in res.power.items():
        assert rate <= 0.13, (outcome, rate)
    assert all(abs(v) < 0.02 for v in res.mean_truth.values())


def test_simulation_recovers_a_known_effect():
    params = nl.SynthParams(hazard_ratio=0.70, session_rate_ratio=1.0)
    res = simulate_power(params, n_per_arm=500, n_sims=150, seed=2)
    truth = res.mean_truth["active_d28"]
    assert truth > 0.08
    # the average estimate sits on the true effect, within Monte Carlo noise
    assert res.mean_estimate["active_d28"] == pytest.approx(truth, abs=0.01)
    # and the simulated power agrees with the formula evaluated at the true effect
    p0 = res.mean_control["active_d28"]
    formula = power_two_proportions(p0, p0 + truth, 500)
    assert res.power["active_d28"] == pytest.approx(formula, abs=0.12)


def test_power_grows_with_sample_size():
    params = nl.SynthParams(hazard_ratio=0.80)
    small = simulate_power(params, 200, n_sims=100, seed=3)
    large = simulate_power(params, 1000, n_sims=100, seed=3)
    assert large.power["active_d28"] > small.power["active_d28"]


def test_power_curve_and_mde_interpolation():
    curve = power_curve(nl.SynthParams(), 500, [0.95, 0.80, 0.65], n_sims=60, seed=4)
    assert list(curve["hazard_ratio"]) == [0.95, 0.80, 0.65]
    assert curve["power_active_d28"].is_monotonic_increasing
    mde = mde_from_curve(curve, "active_d28", 0.80)
    assert mde is not None
    assert curve["true_diff_active_d28"].min() < mde <= curve["true_diff_active_d28"].max()
    assert mde_from_curve(curve.head(1), "active_d28", 0.99) is None
