"""Deterministic subset baselines for the v2 submission supplement.

Selection uses validation objectives only. Test predictions are deliberately
absent from this interface. These are simple references, not reimplementations
of a published ensemble-selection algorithm with replacement.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from ensemble_pruning import EnsembleEvaluator


SIMPLE_METHODS = ("full_ensemble", "single_best", "greedy_forward")
SIMPLE_NAMES = {
    "full_ensemble": "Full ensemble",
    "single_best": "Single best classifier",
    "greedy_forward": "Greedy forward selection without replacement",
}
SELECTION_RULE = "validation error, normalized cost, margin loss, then classifier indices"


@dataclass(frozen=True)
class SimpleResult:
    """A validation-selected path/front and explicit search-work accounting."""

    algorithm: str
    path_masks: np.ndarray
    path_objectives: np.ndarray
    front_masks: np.ndarray
    front_objectives: np.ndarray
    best_mask: np.ndarray
    best_objectives: np.ndarray
    evaluation_count: int
    unique_evaluation_count: int
    runtime_seconds: float


def _key(objectives: np.ndarray, mask: np.ndarray) -> tuple:
    """Use the frozen representative rule, then stable pool-index ties."""
    return (*map(float, objectives), tuple(np.flatnonzero(mask).tolist()))


def run_simple_baseline(evaluator: EnsembleEvaluator, algorithm: str) -> SimpleResult:
    """Return a full-pool point, best singleton, or nondominated greedy path.

    Greedy selection starts empty and evaluates every one-member extension of
    the current subset. It keeps the lexicographically best extension and
    continues to size m. There is no replacement, test-based stopping, or
    fitted threshold. Only the m selected path points enter its final front;
    rejected trial extensions are not added to an all-evaluations archive.
    Counts are 1, m, and m(m+1)/2, respectively, regardless of preexisting cache.
    """
    if algorithm not in SIMPLE_METHODS:
        raise ValueError(f"unknown simple baseline: {algorithm}")
    started = time.perf_counter()
    m = evaluator.n_classifiers
    evaluated: set[tuple[int, ...]] = set()
    requests = 0

    def evaluate(mask: np.ndarray) -> np.ndarray:
        nonlocal requests
        requests += 1
        evaluated.add(tuple(mask.astype(int).tolist()))
        return evaluator.evaluate_objectives(mask)

    masks, objectives = [], []
    if algorithm == "full_ensemble":
        mask = np.ones(m, dtype=bool)
        masks.append(mask)
        objectives.append(evaluate(mask))
    else:
        current = np.zeros(m, dtype=bool)
        for _ in range(1 if algorithm == "single_best" else m):
            trials = []
            for index in np.flatnonzero(~current):
                candidate = current.copy()
                candidate[index] = True
                values = evaluate(candidate)
                trials.append((candidate, values))
            current, values = min(trials, key=lambda pair: _key(pair[1], pair[0]))
            masks.append(current.copy())
            objectives.append(values)

    path_masks = np.asarray(masks, dtype=bool)
    path_objectives = np.asarray(objectives, dtype=float)
    indices = NonDominatedSorting().do(path_objectives, only_non_dominated_front=True)
    # Keep a deterministic mask for each distinct objective point.
    ordered = sorted(indices, key=lambda i: _key(path_objectives[i], path_masks[i]))
    distinct = {}
    for index in ordered:
        distinct.setdefault(tuple(path_objectives[index]), int(index))
    kept = list(distinct.values())
    best = min(kept, key=lambda i: _key(path_objectives[i], path_masks[i]))
    return SimpleResult(
        algorithm, path_masks, path_objectives, path_masks[kept], path_objectives[kept],
        path_masks[best], path_objectives[best], requests, len(evaluated),
        float(time.perf_counter() - started),
    )
