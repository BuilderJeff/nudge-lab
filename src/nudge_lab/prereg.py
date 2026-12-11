"""Fill the pre-registration template from a config."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

from .config import Config
from .power import mde_mean, mde_proportion

_DESCRIPTIONS = {
    "sessions_per_week": "mean sessions per week over the first {rate} days after entry",
    "time_to_lapse": "time to lapse, analyzed with Kaplan-Meier curves, a log-rank test and a Cox model",
}


def describe_outcome(name: str, cfg: Config) -> str:
    """One-line definition of an outcome name used in the config."""
    o = cfg.outcomes
    if name.startswith("active_d"):
        day = name.removeprefix("active_d")
        return (
            f"share of students with at least one session in the {o.active_window_days} days "
            f"starting on day {day} after entry (`{name}`)"
        )
    return _DESCRIPTIONS[name].format(rate=o.rate_window_days) + f" (`{name}`)"


def render_preregistration(cfg: Config) -> str:
    """Return the filled pre-registration markdown."""
    template = resources.files("nudge_lab").joinpath("templates/prereg.md").read_text(encoding="utf-8")
    d, o, e, a = cfg.design, cfg.outcomes, cfg.experiment, cfg.assumptions
    mde_rate = mde_mean(a.sd_sessions_per_week, d.n_per_arm, d.alpha, d.target_power)
    if o.primary.startswith("active_"):
        primary_mde = f"{mde_proportion(a.baseline_primary_rate, d.n_per_arm, d.alpha, d.target_power):.3f} (absolute)"
    else:
        primary_mde = f"{mde_rate:.2f} sessions per week"
    values = {
        "name": e.name,
        "registered_on": e.registered_on,
        "hypothesis": e.hypothesis,
        "population": e.population,
        "control": cfg.control,
        "treatment": cfg.treatment,
        "control_description": e.control_description,
        "treatment_description": e.treatment_description,
        "block_size": str(d.block_size),
        "strata": ", ".join(d.strata) if d.strata else "none",
        "seed": str(e.seed),
        "primary_definition": describe_outcome(o.primary, cfg),
        "secondary_list": "\n".join(f"- {describe_outcome(s, cfg)}" for s in o.secondary),
        "follow_up_days": str(o.follow_up_days),
        "lapse_gap_days": str(o.lapse_gap_days),
        "n_per_arm": str(d.n_per_arm),
        "n_total": str(2 * d.n_per_arm),
        "baseline_rate": f"{a.baseline_primary_rate:.2f}",
        "sd_sessions": f"{a.sd_sessions_per_week:.1f}",
        "alpha": f"{d.alpha:g}",
        "power_pct": f"{d.target_power * 100:.0f}",
        "ci_pct": f"{(1 - d.alpha) * 100:.0f}",
        "mde_primary": primary_mde,
        "mde_rate": f"{mde_rate:.2f}",
    }
    text = template
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    if "{{" in text:
        raise ValueError("template has placeholders that the config did not fill")
    return text


def write_preregistration(cfg: Config, path: str | Path) -> str:
    """Render the pre-registration and write it to ``path``. Returns the text."""
    text = render_preregistration(cfg)
    Path(path).write_text(text, encoding="utf-8")
    return text
