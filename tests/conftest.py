from pathlib import Path

import pytest

import nudge_lab as nl

EXAMPLE_CONFIG = Path(__file__).parent.parent / "examples" / "experiment.toml"


@pytest.fixture(scope="session")
def cfg() -> nl.Config:
    return nl.load_config(EXAMPLE_CONFIG)


@pytest.fixture(scope="session")
def big_experiment():
    """One larger synthetic cohort shared by the estimator tests."""
    return nl.generate_experiment(nl.SynthParams(n=6000, hazard_ratio=0.75, session_rate_ratio=1.10), seed=11)
