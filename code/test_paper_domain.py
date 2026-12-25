"""Check the domain replication against the archived raw and native results."""

import numpy as np
import pytest

from paper_domain import DOMAIN_SOURCE, analyze_domain, validate_domain
from revision_v2_common import ROOT, REFERENCE, load_json


@pytest.fixture(scope="module")
def raw():
    return load_json(ROOT / DOMAIN_SOURCE)


def test_domain_keys(raw):
    with pytest.raises(ValueError, match="missing 1 domain"):
        validate_domain(raw[:-1])
    with pytest.raises(ValueError, match="duplicate domain"):
        validate_domain([raw[0], raw[0]])


def test_domain_budget_and_context(raw):
    pep = next(r for r in raw if r["algorithm"] == "pep_paper")
    with pytest.raises(ValueError, match="incorrect domain budget"):
        validate_domain([{**pep, "evaluation_count": 2000}])
    with pytest.raises(ValueError, match="context"):
        validate_domain([{**pep, "objective_context_id": "changed"}])
    mdep = next(r for r in raw if r["algorithm"] == "mdep_paper")
    with pytest.raises(ValueError, match="initialization"):
        validate_domain([{**mdep, "algorithm_parameters": {}}])


def test_domain_reproduction():
    report = analyze_domain(ROOT)
    counts = report["integrity"]
    assert counts["raw_records"] == 1540 and counts["searches"] == 1400
    assert counts["native_exact_fronts"] == 140 and counts["native_metric_records"] == 700
    assert len(report["dataset_means"]) == 56
    assert len(report["comparisons"]) == 9 and len(report["figure3"]) == 126
    means = {(r["dataset"], r["algorithm"]): r for r in report["dataset_means"]}
    for row in report["figure3"]:
        ds, metric, method = row["dataset"], row["metric"], row["algorithm"]
        assert row["nsga2_minus_algorithm"] == means[ds, "nsga2"][metric] - means[ds, method][metric]
    expected = {
        "test_error": (-0.000233371153776046, 1.0, (6, 3, 5)),
        "selected_count": (-0.408571428571429, 0.0029296875, (11, 3, 0)),
        "algorithm_runtime_seconds": (1.18655329893509, 0.0003662109375, (0, 0, 14)),
    }
    assert len(report["table7"]) == len(expected)
    for row in report["table7"]:
        delta, p, wtl = expected[row["metric"]]
        assert row["pddr_minus_nsga2"] == pytest.approx(delta)
        assert row[REFERENCE] - row["nsga2"] == pytest.approx(delta)
        assert row["holm_pvalue"] == p
        assert tuple(row[k] for k in ("wins", "ties", "losses")) == wtl
    archived = load_json(ROOT / "data/domain_14/native_metrics.json")["summary"]
    native = {(r["dataset"], r["algorithm"]): r for r in archived}
    assert len(report["figure4"]) == len(native) == 28
    for row in report["figure4"]:
        baseline = native.pop((row["dataset"], row["algorithm"]))
        assert row["n"] == 25
        for metric in ("igd_plus_mean", "exact_point_coverage_mean", "hypervolume_mean"):
            np.testing.assert_allclose(row[metric], baseline[metric], rtol=0, atol=1e-12)
