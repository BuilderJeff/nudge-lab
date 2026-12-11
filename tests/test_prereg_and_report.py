import pytest

import nudge_lab as nl
from nudge_lab.config import ConfigError, load_config
from nudge_lab.synth import is_synthetic

from conftest import EXAMPLE_CONFIG


def test_preregistration_is_filled_from_the_config(cfg):
    text = nl.render_preregistration(cfg)
    assert "{{" not in text
    assert cfg.experiment.name in text
    assert str(cfg.experiment.seed) in text
    assert "grade_band, prior_use" in text
    assert "active_d28" in text
    assert "1200 students per arm" in text
    assert chr(0x2014) not in text


def test_config_rejects_an_unknown_outcome(tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text(EXAMPLE_CONFIG.read_text().replace('primary = "active_d28"', 'primary = "active_d99"'))
    with pytest.raises(ConfigError, match="unknown outcome"):
        load_config(bad)


def test_config_rejects_unknown_keys(tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text(EXAMPLE_CONFIG.read_text().replace("alpha = 0.05", "alpha = 0.05\nalfa = 1"))
    with pytest.raises(ConfigError, match="unknown keys"):
        load_config(bad)


def test_synthetic_tables_are_labeled(big_experiment):
    assert is_synthetic(big_experiment.students)
    assert (big_experiment.sessions["data_source"] == "SYNTHETIC").all()
    assert big_experiment.label == "SYNTHETIC DATA"


def test_generator_is_reproducible():
    a = nl.generate_experiment(nl.SynthParams(n=300), seed=1)
    b = nl.generate_experiment(nl.SynthParams(n=300), seed=1)
    assert a.audit["assignment_sha256"] == b.audit["assignment_sha256"]
    assert a.sessions.equals(b.sessions)


def test_report_is_stamped_and_contains_the_curve(cfg, tmp_path):
    exp = nl.generate_experiment(nl.SynthParams(n=600), seed=3)
    results = nl.run_preregistered_analysis(cfg, exp.students, exp.sessions)
    html = nl.build_html_report(results, cfg, exp.audit, exp.truth)
    assert html.count("SYNTHETIC DATA") >= 2
    assert "data:image/png;base64," in html
    assert "Log-rank" in html
    path = tmp_path / "report.html"
    nl.write_html_report(path, results, cfg, exp.audit, exp.truth)
    assert path.stat().st_size > 10_000


def test_report_for_unlabeled_data_has_no_synthetic_banner(cfg):
    exp = nl.generate_experiment(nl.SynthParams(n=600), seed=3)
    students = exp.students.drop(columns="data_source")
    results = nl.run_preregistered_analysis(cfg, students, exp.sessions.drop(columns="data_source"))
    html = nl.build_html_report(results, cfg, exp.audit)
    assert "SYNTHETIC DATA" not in html
