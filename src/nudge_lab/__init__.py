"""nudge-lab: design and analysis tools for randomized field experiments on learning persistence."""

from ._version import __version__
from .analysis import (
    cox_hazard_ratio,
    holm_adjust,
    itt_effect,
    kaplan_meier,
    logrank_test,
)
from .config import Config, load_config
from .outcomes import OutcomeSpec, build_outcomes
from .pipeline import run_preregistered_analysis
from .power import mde_mean, mde_proportion, power_curve, simulate_power
from .prereg import render_preregistration, write_preregistration
from .randomize import assign_blocked, balance_table, verify_audit, write_audit_log
from .report import build_html_report, write_html_report
from .synth import SynthParams, generate_experiment

__all__ = [
    "__version__", "Config", "OutcomeSpec", "SynthParams",
    "assign_blocked", "balance_table", "build_html_report", "build_outcomes",
    "cox_hazard_ratio", "generate_experiment", "holm_adjust", "itt_effect",
    "kaplan_meier", "load_config", "logrank_test", "mde_mean", "mde_proportion",
    "power_curve", "render_preregistration", "run_preregistered_analysis",
    "simulate_power", "verify_audit", "write_audit_log", "write_html_report",
    "write_preregistration",
]
