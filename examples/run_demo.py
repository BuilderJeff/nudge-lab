"""End-to-end demo on SYNTHETIC DATA.

1. Write the pre-registration from the config.
2. Simulate a cohort, randomize it in blocks and save the audit log.
3. Run the pre-registered analysis and write an HTML report.

Run from the repository root:  python examples/run_demo.py
Outputs go to examples/output/.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import nudge_lab as nl

HERE = Path(__file__).parent
OUT = HERE / "output"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    cfg = nl.load_config(HERE / "experiment.toml")

    nl.write_preregistration(cfg, OUT / "preregistration.md")

    params = replace(
        nl.SynthParams(follow_up_days=cfg.outcomes.follow_up_days, n=2 * cfg.design.n_per_arm),
        **cfg.synthetic,
    )
    exp = nl.generate_experiment(
        params,
        seed=cfg.experiment.seed,
        arms=cfg.experiment.arms,
        strata_cols=cfg.design.strata,
        block_size=cfg.design.block_size,
    )
    assert nl.verify_audit(exp.students, exp.audit)
    nl.write_audit_log(exp.audit, OUT / "randomization_audit.json")
    exp.students.to_csv(OUT / "synthetic_students.csv", index=False)
    exp.sessions.to_csv(OUT / "synthetic_sessions.csv", index=False)

    results = nl.run_preregistered_analysis(cfg, exp.students, exp.sessions)
    nl.write_html_report(OUT / "report.html", results, cfg, exp.audit, exp.truth)

    p = results.primary
    print("SYNTHETIC DATA. Not real users.")
    print(f"students: {len(exp.students)}, sessions: {len(exp.sessions)}")
    print(f"primary {p.outcome}: control {p.mean_control:.3f}, treated {p.mean_treatment:.3f}, "
          f"ITT {p.estimate:+.3f} (95% CI {p.ci_low:+.3f} to {p.ci_high:+.3f}), p = {p.p_value:.4f}")
    print(f"log-rank p = {results.logrank.p_value:.4f}")
    if results.cox is not None:
        print(f"Cox hazard ratio {results.cox.hazard_ratio:.2f}")
    print(f"report: {OUT / 'report.html'}")


if __name__ == "__main__":
    main()
