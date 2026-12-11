"""Experiment configuration loaded from a TOML file.

The same file drives the pre-registration document, the randomization and the
analysis, so the three cannot drift apart.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when a config file is missing a field or has an invalid one."""


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    hypothesis: str
    seed: int
    arms: tuple[str, str]
    control_description: str
    treatment_description: str
    population: str
    registered_on: str = "TO BE FILLED IN BEFORE ANY OUTCOME DATA IS SEEN"


@dataclass(frozen=True)
class DesignConfig:
    strata: tuple[str, ...]
    block_size: int
    n_per_arm: int
    alpha: float = 0.05
    target_power: float = 0.80


@dataclass(frozen=True)
class OutcomeConfig:
    primary: str
    secondary: tuple[str, ...]
    persistence_days: tuple[int, ...] = (14, 28)
    active_window_days: int = 7
    lapse_gap_days: int = 7
    rate_window_days: int = 28
    follow_up_days: int = 56

    def allowed_names(self) -> set[str]:
        names = {f"active_d{d}" for d in self.persistence_days}
        return names | {"sessions_per_week", "time_to_lapse"}


@dataclass(frozen=True)
class AssumptionConfig:
    """Planning inputs for the power section. These are guesses made before data."""

    baseline_primary_rate: float
    sd_sessions_per_week: float


@dataclass(frozen=True)
class Config:
    experiment: ExperimentConfig
    design: DesignConfig
    outcomes: OutcomeConfig
    assumptions: AssumptionConfig
    synthetic: dict[str, Any] = field(default_factory=dict)

    @property
    def control(self) -> str:
        return self.experiment.arms[0]

    @property
    def treatment(self) -> str:
        return self.experiment.arms[1]


def _build(cls: type, table: dict[str, Any], section: str) -> Any:
    known = {f.name for f in fields(cls)}
    unknown = set(table) - known
    if unknown:
        raise ConfigError(f"[{section}] has unknown keys: {sorted(unknown)}")
    kwargs = {}
    for key, value in table.items():
        kwargs[key] = tuple(value) if isinstance(value, list) else value
    try:
        return cls(**kwargs)
    except TypeError as exc:
        raise ConfigError(f"[{section}] is incomplete: {exc}") from exc


def _validate(cfg: Config) -> None:
    if len(cfg.experiment.arms) != 2 or len(set(cfg.experiment.arms)) != 2:
        raise ConfigError("arms must list exactly two distinct names, control first")
    d = cfg.design
    if d.block_size % 2 != 0 or d.block_size < 2:
        raise ConfigError("block_size must be an even number of at least 2")
    if d.n_per_arm < 2:
        raise ConfigError("n_per_arm must be at least 2")
    if not 0 < d.alpha < 1 or not 0 < d.target_power < 1:
        raise ConfigError("alpha and target_power must be strictly between 0 and 1")
    o = cfg.outcomes
    allowed = o.allowed_names()
    for name in (o.primary, *o.secondary):
        if name not in allowed:
            raise ConfigError(f"unknown outcome {name!r}, allowed: {sorted(allowed)}")
    if o.primary == "time_to_lapse":
        raise ConfigError("the primary outcome must be a persistence share or sessions_per_week")
    if o.primary in o.secondary:
        raise ConfigError("the primary outcome cannot also be listed as secondary")
    if max(o.persistence_days) + o.active_window_days > o.follow_up_days:
        raise ConfigError("follow_up_days is too short for the longest persistence window")
    if o.rate_window_days > o.follow_up_days:
        raise ConfigError("rate_window_days cannot exceed follow_up_days")
    if not 0 < cfg.assumptions.baseline_primary_rate < 1:
        raise ConfigError("baseline_primary_rate must be a proportion")


def load_config(path: str | Path) -> Config:
    """Read and validate a TOML experiment config."""
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    for section in ("experiment", "design", "outcomes", "assumptions"):
        if section not in raw:
            raise ConfigError(f"missing [{section}] table")
    cfg = Config(
        experiment=_build(ExperimentConfig, raw["experiment"], "experiment"),
        design=_build(DesignConfig, raw["design"], "design"),
        outcomes=_build(OutcomeConfig, raw["outcomes"], "outcomes"),
        assumptions=_build(AssumptionConfig, raw["assumptions"], "assumptions"),
        synthetic=dict(raw.get("synthetic", {})),
    )
    _validate(cfg)
    return cfg
