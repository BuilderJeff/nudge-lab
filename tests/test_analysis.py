import sys

import numpy as np
import pandas as pd
import pytest

import nudge_lab as nl
from nudge_lab.analysis import kaplan_meier, survival_at
from nudge_lab.outcomes import OutcomeSpec, build_outcomes, outcomes_from_matrix

C, T = "control", "progress_display"


def _analyze(exp):
    return nl.build_outcomes(exp.students, exp.sessions, OutcomeSpec(follow_up_days=exp.params.follow_up_days))


def test_itt_exact_arithmetic_on_a_tiny_table():
    df = pd.DataFrame({"arm": [C, C, C, T, T, T], "y": [0.0, 0.0, 3.0, 2.0, 4.0, 6.0]})
    r = nl.itt_effect(df, "y", C, T)
    assert r.estimate == pytest.approx(3.0)
    assert r.se == pytest.approx(np.sqrt(3 / 3 + 4 / 3))
    assert r.ci_low < 3.0 < r.ci_high


def test_stratified_itt_weights_strata_by_size():
    df = pd.DataFrame(
        {
            "arm": [C, C, T, T] * 2 + [C, C, T, T],
            "s": ["a"] * 8 + ["b"] * 4,
            "y": [0, 1, 1, 2] * 2 + [0, 1, 4, 5],
        }
    )
    r = nl.itt_effect(df, "y", C, T, strata_cols=["s"])
    assert r.estimate == pytest.approx((8 / 12) * 1.0 + (4 / 12) * 4.0)
    assert r.stratified


def test_itt_recovers_known_effect_on_synthetic_data(big_experiment):
    data = _analyze(big_experiment)
    for outcome in ("active_d14", "active_d28", "sessions_per_week"):
        r = nl.itt_effect(data, outcome, C, T, strata_cols=["grade_band", "prior_use"])
        truth = big_experiment.truth[f"ate_{outcome}"]
        assert abs(r.estimate - truth) < 3.5 * r.se, outcome
        assert truth > 0
    primary = nl.itt_effect(data, "active_d28", C, T)
    assert primary.ci_low < big_experiment.truth["ate_active_d28"] < primary.ci_high
    assert primary.p_value < 0.001


def test_itt_finds_nothing_when_there_is_no_effect():
    exp = nl.generate_experiment(nl.SynthParams(n=4000, hazard_ratio=1.0, session_rate_ratio=1.0), seed=5)
    data = _analyze(exp)
    r = nl.itt_effect(data, "active_d28", C, T)
    assert abs(r.estimate - exp.truth["ate_active_d28"]) < 3.5 * r.se
    assert exp.truth["ate_active_d28"] == 0.0


def test_kaplan_meier_by_hand():
    km = kaplan_meier([1, 2, 2, 3, 4], [1, 1, 0, 1, 0])
    # at risk 5, 4, 2 with one event each at t = 1, 2 (one event, one censor), 3
    assert km["survival"].tolist() == pytest.approx([1.0, 0.8, 0.6, 0.3])
    assert survival_at(km, 2.5) == pytest.approx(0.6)
    assert (km["ci_low"] <= km["survival"]).all() and (km["survival"] <= km["ci_high"]).all()


def test_logrank_and_km_match_lifelines(big_experiment):
    lifelines = pytest.importorskip("lifelines")
    from lifelines.statistics import logrank_test as ll_logrank

    data = _analyze(big_experiment)
    treated = (data["arm"] == T).to_numpy()
    mine = nl.logrank_test(data["time_to_lapse"], data["lapsed"], treated)
    ref = ll_logrank(data.loc[treated, "time_to_lapse"], data.loc[~treated, "time_to_lapse"],
                     data.loc[treated, "lapsed"], data.loc[~treated, "lapsed"])
    assert mine.statistic == pytest.approx(ref.test_statistic, rel=1e-6)
    assert mine.p_value == pytest.approx(ref.p_value, rel=1e-4)

    d = data[treated]
    km = kaplan_meier(d["time_to_lapse"], d["lapsed"])
    fitted = lifelines.KaplanMeierFitter().fit(d["time_to_lapse"], d["lapsed"])
    for t in (5, 14, 28):
        assert survival_at(km, t) == pytest.approx(float(fitted.predict(t)), abs=1e-9)


def test_cox_points_the_right_way(big_experiment):
    pytest.importorskip("lifelines")
    data = _analyze(big_experiment)
    cox = nl.cox_hazard_ratio(data, T, strata_cols=["grade_band", "prior_use"])
    assert cox is not None
    assert cox.ci_high < 1.0
    assert 0.65 < cox.hazard_ratio < 0.95


def test_cox_falls_back_without_lifelines(big_experiment, monkeypatch):
    monkeypatch.setitem(sys.modules, "lifelines", None)
    data = _analyze(big_experiment)
    assert nl.cox_hazard_ratio(data, T) is None


def test_holm_adjustment():
    assert nl.holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_lapse_definition_on_a_hand_built_log():
    spec = OutcomeSpec(follow_up_days=30, persistence_days=(14,), lapse_gap_days=7, rate_window_days=28)
    sessions = pd.DataFrame({"student_id": ["a", "a", "a", "b", "b", "c"], "day": [0, 3, 20, 0, 6, 0]})
    students = pd.DataFrame({"student_id": ["a", "b", "c", "d"]})
    out = build_outcomes(students, sessions, spec)
    # a: gap from day 3 to 20 exceeds 7, so lapse time 3. b: last seen day 6, then more than 7 quiet days.
    # c: only day 0, lapse time 0. d: never seen, lapse time 0 (anchored at entry).
    assert out["time_to_lapse"].tolist() == [3, 6, 0, 0]
    assert out["lapsed"].tolist() == [1, 1, 1, 1]
    assert out["active_d14"].tolist() == [1, 0, 0, 0]
    assert out["sessions_per_week"].tolist() == pytest.approx([3 / 4, 2 / 4, 1 / 4, 0])


def test_log_to_outcomes_matches_simulator_matrix(big_experiment):
    from_logs = _analyze(big_experiment)
    c0, c1 = big_experiment.potential["control"], big_experiment.potential["treatment"]
    treated = (big_experiment.students["arm"] == T).to_numpy()
    observed = np.where(treated[:, None], c1, c0)
    direct = outcomes_from_matrix(observed, OutcomeSpec())
    for col in ("active_d28", "sessions_per_week", "time_to_lapse", "lapsed"):
        assert from_logs[col].to_numpy() == pytest.approx(direct[col].to_numpy())
