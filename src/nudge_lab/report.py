"""Write a short, self-contained HTML report with the survival curve."""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import Config  # noqa: E402
from .pipeline import AnalysisResults  # noqa: E402
from .synth import SYNTHETIC_LABEL  # noqa: E402

_STYLE = """
body{font:16px/1.55 Georgia,serif;max-width:46rem;margin:2rem auto;padding:0 1rem;color:#1c1c1c}
h1{font-size:1.5rem;margin-bottom:.2rem} h2{font-size:1.1rem;margin-top:2rem;border-bottom:1px solid #ccc}
table{border-collapse:collapse;margin:.8rem 0;font:14px/1.4 ui-monospace,Menlo,monospace}
th,td{padding:.25rem .7rem;border-bottom:1px solid #ddd;text-align:right}
th:first-child,td:first-child{text-align:left}
.banner{background:#7a1f1f;color:#fff;padding:.6rem 1rem;font:600 14px/1.4 sans-serif;letter-spacing:.04em}
.note{color:#555;font-size:.92rem} img{max-width:100%}
"""


def survival_figure(results: AnalysisResults, cfg: Config) -> str:
    """Kaplan-Meier curves by arm as a base64 PNG. Synthetic data is stamped on the plot."""
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=130)
    colors = {cfg.control: "#555555", cfg.treatment: "#1f5fa8"}
    for arm, km in results.km.items():
        ax.step(km["time"], km["survival"], where="post", color=colors.get(arm), label=arm, lw=1.8)
        ax.fill_between(km["time"], km["ci_low"], km["ci_high"], step="post", color=colors.get(arm), alpha=0.15, lw=0)
    ax.set_xlabel("Days since entry")
    ax.set_ylabel("Share not yet lapsed")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, max(km["time"].max() for km in results.km.values()) + 1)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="upper right")
    if results.synthetic:
        ax.set_title(SYNTHETIC_LABEL, color="#7a1f1f", fontsize=11, fontweight="bold")
        ax.text(0.5, 0.5, SYNTHETIC_LABEL, transform=ax.transAxes, ha="center", va="center",
                fontsize=34, color="#7a1f1f", alpha=0.12, rotation=20, fontweight="bold")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _itt_rows(results: AnalysisResults, cfg: Config) -> str:
    pct = f"{(1 - cfg.design.alpha) * 100:.0f}"
    rows = [f"<tr><th>Outcome</th><th>Control</th><th>Treated</th><th>Effect</th><th>{pct}% CI</th><th>p</th><th>Holm p</th></tr>"]
    entries = [(results.primary, None, "primary")] + [
        (r, p, "secondary") for r, p in zip(results.secondary, results.secondary_holm_p)
    ]
    for r, holm, kind in entries:
        holm_txt = "n/a" if holm is None else f"{holm:.3f}"
        rows.append(
            f"<tr><td>{html.escape(r.outcome)} ({kind})</td><td>{r.mean_control:.3f}</td>"
            f"<td>{r.mean_treatment:.3f}</td><td>{r.estimate:+.3f}</td>"
            f"<td>[{r.ci_low:+.3f}, {r.ci_high:+.3f}]</td><td>{r.p_value:.3f}</td><td>{holm_txt}</td></tr>"
        )
    return "\n".join(rows)


def build_html_report(
    results: AnalysisResults,
    cfg: Config,
    audit: dict[str, Any],
    truth: dict[str, float] | None = None,
) -> str:
    """Return the report as an HTML string.

    For synthetic data the report is stamped SYNTHETIC DATA at the top and on the
    figure. ``truth`` is the effect the generator was told to use and is shown only
    for synthetic runs.
    """
    synthetic = results.synthetic
    e = cfg.experiment
    parts = []
    if synthetic:
        parts.append(
            f'<div class="banner">{SYNTHETIC_LABEL}. Simulated students, simulated sessions. '
            "Nothing on this page describes real users or a real product.</div>"
        )
    parts.append(f"<h1>{html.escape(e.name)}</h1>")
    parts.append(f'<p class="note">Hypothesis: {html.escape(e.hypothesis)}</p>')

    parts.append("<h2>Design</h2>")
    parts.append(
        f"<p>{audit['n_units']} students, randomized in blocks of {audit['block_size']} within "
        f"{html.escape(', '.join(audit['strata_cols']) or 'no strata')}. Seed {audit['seed']}. "
        f'Assignment hash <code>{audit["assignment_sha256"][:16]}</code>.</p>'
    )
    bal = results.balance
    parts.append(
        f"<p>Baseline balance: largest absolute standardized mean difference is "
        f"{bal['smd'].abs().max():.3f} across {len(bal)} covariate levels.</p>"
    )

    parts.append("<h2>Intent-to-treat estimates</h2>")
    parts.append(f"<table>{_itt_rows(results, cfg)}</table>")
    parts.append(
        '<p class="note">Effects are differences in means (shares for the active outcomes), '
        "averaged across strata. Holm p-values adjust across the secondary family only.</p>"
    )

    parts.append("<h2>Time to lapse</h2>")
    parts.append(f'<img alt="Kaplan-Meier curves by arm" src="data:image/png;base64,{survival_figure(results, cfg)}">')
    lr = results.logrank
    parts.append(f"<p>Log-rank test: chi-square {lr.statistic:.2f} on 1 df, p = {lr.p_value:.4f}.</p>")
    if results.cox is not None:
        c = results.cox
        parts.append(
            f"<p>Cox model, stratified by {html.escape(', '.join(c.stratified_by) or 'nothing')}: hazard ratio "
            f"{c.hazard_ratio:.2f} (95% CI {c.ci_low:.2f} to {c.ci_high:.2f}), p = {c.p_value:.4f}. "
            "A ratio below 1 means the treated arm lapses more slowly.</p>"
        )
    else:
        parts.append('<p class="note">Cox model skipped because lifelines is not installed. '
                     "Install with <code>pip install nudge-lab[cox]</code>.</p>")

    if synthetic and truth:
        parts.append("<h2>What the generator was told</h2>")
        parts.append(
            f"<p>Hazard ratio built into the simulation: {truth['hazard_ratio']:.2f}. "
            f"Session rate ratio: {truth['session_rate_ratio']:.2f}. "
            "Finite-sample true effects in this cohort, computed from both potential outcomes:</p><ul>"
            + "".join(
                f"<li>{html.escape(k.removeprefix('ate_'))}: {v:+.3f}</li>"
                for k, v in truth.items() if k.startswith("ate_")
            )
            + "</ul>"
        )
    parts.append(
        '<p class="note">Generated by nudge-lab. The analysis follows the pre-registration written '
        "from the same config file.</p>"
    )
    title = f"{SYNTHETIC_LABEL}: {e.name}" if synthetic else e.name
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>'
        f"<style>{_STYLE}</style></head><body>\n" + "\n".join(parts) + "\n</body></html>\n"
    )


def write_html_report(path: str | Path, *args: Any, **kwargs: Any) -> None:
    Path(path).write_text(build_html_report(*args, **kwargs), encoding="utf-8")
