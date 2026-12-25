"""Check paired inference, sign conventions, and the published comparison families."""

import numpy as np
import pytest

from analyze_revision_v2 import compute_analysis
from paper_inputs import ARCHIVE, SOURCE, check, verify
from paper_statistics import ZERO_ATOL, compare, holm_adjust
from revision_v2_common import file_digest


def test_zero_rule_affects_only_inference_not_raw_means():
    zero = compare([ZERO_ATOL, -ZERO_ATOL/2], [0, 0])
    assert zero["ties"] == 2 and zero["pvalue"] == 1
    assert zero["mean_difference"] == ZERO_ATOL/4
    # Midranks [1.5, 1.5, 3] with signs [+,+,-] have zero signed sum.
    mixed = compare([0, 0, 2], [1, 1, 0])
    assert mixed["pvalue"] == 1 and mixed["rank_biserial_favors_reference"] == 0
    lower = compare([0]*5, [1]*5)
    higher = compare([0]*5, [1]*5, higher_is_better=True)
    assert lower["ci"] == higher["ci"] == [-1, -1]
    assert lower["wins"] == higher["losses"] == 5
    assert lower["pvalue"] == higher["pvalue"] == 0.0625


@pytest.mark.parametrize("values", [[], [-0.1], [1.001], [np.nan], [np.inf]])
def test_invalid_probabilities(values):
    with pytest.raises(ValueError):
        holm_adjust(values)


def test_input_corruption(tmp_path):
    path = tmp_path / "fold.json"
    with pytest.raises(ValueError, match="missing or changed"):
        check(path, "bad")
    path.write_text("[]")
    original = file_digest(path)
    path.write_text("[1]")
    with pytest.raises(ValueError, match="missing or changed"):
        check(path, original)


def test_main_paper_regression():
    report, records, folds = compute_analysis(ARCHIVE, SOURCE, verify(ARCHIVE))
    assert len(records) == 3220 and len(folds) == 980
    assert not any(row.get("points_outside_reference") for row in records)
    for groups in report["statistics"].values():
        for name, expected in (("all_datasets", 0.00048828125), ("development", 0.015625),
                               ("independent_confirmation", 0.25)):
            rows = groups[name]["comparisons"]
            assert len(rows) == 44
            for metric in ("igd_plus", "hypervolume"):
                comparisons = {r["comparator"]:r for r in rows if r["metric"] == metric}
                assert len(comparisons) == 4
                for baseline in ("nsga2", "moead"):
                    assert comparisons[baseline]["holm_pvalue"] == expected
                    assert comparisons[baseline]["losses"] == 0
        costs = {r["comparator"]: r for r in groups["all_datasets"]["comparisons"]
                 if r["metric"] == "normalized_cost"}
        assert len(costs) == 6
        assert costs["single_best"]["holm_pvalue"] == 0.0048828125
        assert costs["greedy_forward"]["holm_pvalue"] == 0.134765625
