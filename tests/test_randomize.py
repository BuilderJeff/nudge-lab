import numpy as np
import pandas as pd
import pytest

import nudge_lab as nl
from nudge_lab.synth import draw_covariates


@pytest.fixture
def units() -> pd.DataFrame:
    return draw_covariates(2000, np.random.default_rng(3))


ARMS = ("control", "progress_display")
STRATA = ["grade_band", "prior_use"]


def test_arm_counts_balanced_within_every_stratum(units):
    assigned, audit = nl.assign_blocked(units, seed=1, arms=ARMS, strata_cols=STRATA, block_size=4)
    counts = assigned.groupby(STRATA + ["arm"], observed=True).size().unstack("arm")
    assert (counts.max(axis=1) - counts.min(axis=1)).max() <= 2
    assert len(audit["strata"]) == 9


def test_block_size_two_gives_imbalance_of_at_most_one(units):
    assigned, _ = nl.assign_blocked(units, seed=1, arms=ARMS, strata_cols=STRATA, block_size=2)
    counts = assigned.groupby(STRATA + ["arm"], observed=True).size().unstack("arm")
    assert (counts.max(axis=1) - counts.min(axis=1)).max() <= 1


def test_covariates_balanced_by_standardized_difference(units):
    assigned, _ = nl.assign_blocked(units, seed=2, arms=ARMS, strata_cols=STRATA)
    table = nl.balance_table(assigned, ["grade_band", "prior_use", "platform"], *ARMS)
    stratified = table[table["covariate"].str.startswith(("grade_band", "prior_use"))]
    assert stratified["smd"].abs().max() < 0.01
    assert table["smd"].abs().max() < 0.1


def test_same_seed_same_assignment_different_seed_differs(units):
    a, log_a = nl.assign_blocked(units, seed=5, arms=ARMS, strata_cols=STRATA)
    b, log_b = nl.assign_blocked(units, seed=5, arms=ARMS, strata_cols=STRATA)
    c, log_c = nl.assign_blocked(units, seed=6, arms=ARMS, strata_cols=STRATA)
    assert log_a["assignment_sha256"] == log_b["assignment_sha256"]
    assert log_a["assignment_sha256"] != log_c["assignment_sha256"]
    assert (a["arm"] == b["arm"]).all()


def test_input_row_order_does_not_matter(units):
    a, log_a = nl.assign_blocked(units, seed=5, arms=ARMS, strata_cols=STRATA)
    shuffled = units.sample(frac=1, random_state=0)
    b, log_b = nl.assign_blocked(shuffled, seed=5, arms=ARMS, strata_cols=STRATA)
    assert log_a["assignment_sha256"] == log_b["assignment_sha256"]


def test_strata_use_independent_streams(units):
    full, _ = nl.assign_blocked(units, seed=9, arms=ARMS, strata_cols=STRATA)
    dropped = units[~((units.grade_band == "middle") & (units.prior_use == "low"))]
    part, _ = nl.assign_blocked(dropped, seed=9, arms=ARMS, strata_cols=STRATA)
    merged = part.merge(full, on="student_id", suffixes=("_part", "_full"))
    assert (merged["arm_part"] == merged["arm_full"]).all()


def test_audit_log_detects_tampering(units):
    assigned, audit = nl.assign_blocked(units, seed=4, arms=ARMS, strata_cols=STRATA)
    assert nl.verify_audit(assigned, audit)
    tampered = assigned.copy()
    tampered["arm"] = tampered["arm"].astype(str)
    tampered.loc[0, "arm"] = ARMS[1] if tampered.loc[0, "arm"] == ARMS[0] else ARMS[0]
    assert not nl.verify_audit(tampered, audit)
    assert audit["seed"] == 4
    assert sum(s["n"] for s in audit["strata"]) == len(units)


def test_input_validation(units):
    with pytest.raises(ValueError, match="multiple"):
        nl.assign_blocked(units, seed=1, arms=ARMS, block_size=3)
    with pytest.raises(ValueError, match="duplicates"):
        nl.assign_blocked(pd.concat([units, units.head(1)]), seed=1, arms=ARMS)
    with pytest.raises(ValueError, match="not found"):
        nl.assign_blocked(units, seed=1, arms=ARMS, strata_cols=["nope"])
