"""Meaningful checks for selection, historical fairness and dataset inference."""

from copy import deepcopy

import numpy as np
import pytest

from analyze_revision_v2 import average_rows, exact_signed_rank, holm_adjust
from batch_runner import _array_digest
from ensemble_pruning import EnsembleEvaluator
from revision_v2_common import digest, verify_predictions
from run_revision_v2 import ensure_manifest
from simple_baselines import run_simple_baseline


def evaluator():
    return EnsembleEvaluator(
        np.array([[0, 0, 1, 1], [0, 1, 1, 0], [1, 1, 1, 1]]),
        np.array([0, 1, 1, 0]), np.array([1.0, 2.0, 4.0]),
    )


def test_natural_budgets_and_forward_no_replacement():
    for algorithm, count in (("full_ensemble", 1), ("single_best", 3), ("greedy_forward", 6)):
        result = run_simple_baseline(evaluator(), algorithm)
        assert result.evaluation_count == result.unique_evaluation_count == count
        if algorithm == "greedy_forward":
            assert result.path_masks.sum(axis=1).tolist() == [1, 2, 3]
            assert np.all(result.path_masks[:-1] <= result.path_masks[1:])
            assert all(any(np.array_equal(mask, path) for path in result.path_masks) for mask in result.front_masks)
    best = run_simple_baseline(evaluator(), "single_best")
    assert best.best_mask.tolist() == [False, True, False]  # validation-perfect singleton


def test_tied_accuracy_uses_cost_then_stable_pool_index():
    predictions = np.array([[0, 1], [0, 1], [0, 1]])
    pool = EnsembleEvaluator(predictions, np.array([0, 1]), np.array([2., 1., 1.]))
    best = run_simple_baseline(pool, "single_best")
    assert best.best_mask.tolist() == [False, True, False]
    greedy = run_simple_baseline(pool, "greedy_forward")
    assert greedy.best_mask.tolist() == best.best_mask.tolist()


def test_cache_does_not_falsify_request_accounting_or_selection():
    pool = evaluator()
    first = run_simple_baseline(pool, "greedy_forward")
    second = run_simple_baseline(pool, "greedy_forward")
    assert np.array_equal(first.path_masks, second.path_masks)
    assert first.evaluation_count == second.evaluation_count == 6
    assert first.unique_evaluation_count == second.unique_evaluation_count == 6


def test_historical_hash_mismatch_is_not_silently_accepted():
    val = np.zeros((12, 2), dtype=int)
    test = np.ones((12, 3), dtype=int)
    y_val, y_test = np.zeros(2, dtype=int), np.ones(3, dtype=int)
    names = [f"model{i}" for i in range(12)]
    context = {"classifier_names": names}
    arrays = (val, y_val, test, y_test)
    for name, array in zip(("validation_predictions", "validation_labels", "test_predictions", "test_labels"), arrays):
        context[name + "_sha256"] = _array_digest(array)
    verify_predictions(context, names, *arrays)
    wrong = test.copy()
    wrong[0, 0] = 0
    with pytest.raises(ValueError, match="test_predictions hash mismatch"):
        verify_predictions(context, names, val, y_val, wrong, y_test)
    with pytest.raises(ValueError, match="classifier order"):
        verify_predictions(context, list(reversed(names)), *arrays)


def test_resumption_rejects_changed_code_or_source(tmp_path):
    manifest = {"protocol": {"cost_source": "original"}}
    manifest["signature"] = digest(manifest["protocol"])
    ensure_manifest(tmp_path / "manifest.json", manifest)
    ensure_manifest(tmp_path / "manifest.json", manifest)
    changed = deepcopy(manifest)
    changed["protocol"]["cost_source"] = "remeasured"
    changed["signature"] = digest(changed["protocol"])
    with pytest.raises(ValueError, match="manifest differs"):
        ensure_manifest(tmp_path / "manifest.json", changed)


def test_exact_signed_rank_direction_ties_zeros_and_confirmation_limit():
    smaller = np.arange(5, dtype=float)
    larger = smaller + 1
    result = exact_signed_rank(smaller, larger, higher_is_better=False)
    assert result["pvalue"] == 0.0625
    assert result["wins"] == 5
    assert result["rank_biserial_favors_reference"] == 1.0
    opposite = exact_signed_rank(smaller, larger, higher_is_better=True)
    assert opposite["losses"] == 5
    assert opposite["rank_biserial_favors_reference"] == -1.0
    zero = exact_signed_rank(smaller, smaller, higher_is_better=False)
    assert zero["pvalue"] == 1.0 and zero["n_nonzero"] == 0
    mixed = exact_signed_rank([0, 1, 2], [0, 2, 1], higher_is_better=False)
    assert mixed["pvalue"] == 1.0 and mixed["n_nonzero"] == 2
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_optimizer_repeats_are_averaged_before_equal_fold_means():
    rows = []
    for fold, value in ((0, 0.1), (1, 0.3)):
        rows.extend({"dataset": "x", "fold": fold, "algorithm": "stochastic", "test_error": value} for _ in range(5))
        rows.append({"dataset": "x", "fold": fold, "algorithm": "deterministic", "test_error": value})
    fold_means = average_rows(rows, ("dataset", "fold", "algorithm"))
    assert sorted(row["averaged_records"] for row in fold_means) == [1, 1, 5, 5]
    dataset_means = average_rows(fold_means, ("dataset", "algorithm"))
    assert all(row["averaged_records"] == 2 for row in dataset_means)
    assert all(row["test_error"] == pytest.approx(0.2) for row in dataset_means)
