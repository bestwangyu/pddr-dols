"""Paired dataset inference shared by the main and domain paper analyses."""

import numpy as np
from scipy.stats import rankdata

ZERO_ATOL = 1e-12
BOOTSTRAP_SAMPLES = 20_000
BOOTSTRAP_SEED = 20260822


def _vector(x):
    observations = np.asarray(x, dtype=float)
    if observations.ndim != 1 or not observations.size or not np.isfinite(observations).all():
        raise ValueError("expected nonempty finite 1-D observations")
    return observations


def exact_signed_rank(x, y, *, higher_is_better=False):
    """Two-sided conditional Wilcoxon test over all signs of nonzero midranks."""
    x, y = _vector(x), _vector(y)
    if x.shape != y.shape:
        raise ValueError("paired vectors must have the same length")
    advantage = x - y if higher_is_better else y - x
    differences = advantage[np.abs(advantage) > ZERO_ATOL]
    n = len(differences)
    if n > 20:
        raise ValueError("exact enumeration limited to 20 nonzero datasets")
    pvalue, effect = 1.0, 0.0
    if n:
        # Doubled midranks are integers, so the two-sided tail includes equality exactly.
        ranks = (2 * rankdata(np.abs(differences), method="average")).astype(np.int64)
        observed = int(np.sign(differences) @ ranks)
        sums = np.zeros(1, dtype=np.int64)
        for rank in ranks:
            sums = np.concatenate((sums - rank, sums + rank))
        pvalue = float(np.mean(np.abs(sums) >= abs(observed)))
        effect = float(observed / ranks.sum())
    return {
        "n_datasets": len(x), "n_nonzero": n,
        "wins": int(np.sum(differences > 0)), "ties": len(x) - n,
        "losses": int(np.sum(differences < 0)), "pvalue": pvalue,
        "rank_biserial_favors_reference": effect,
    }


def holm_adjust(pvalues):
    """Step-down adjusted probabilities returned in original comparator order."""
    values = _vector(pvalues)
    if np.any((values < 0) | (values > 1)):
        raise ValueError("p-values outside [0, 1]")
    order = np.argsort(values, kind="stable")
    result = np.empty_like(values)
    result[order] = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return result.tolist()


def bootstrap_ci(values, *, seed=BOOTSTRAP_SEED, samples=BOOTSTRAP_SAMPLES):
    """Percentile CI of the equal-dataset mean; the input is already paired."""
    values = _vector(values)
    if samples < 100:
        raise ValueError("at least 100 bootstrap resamples required")
    indices = np.random.default_rng(seed).integers(0, len(values), size=(samples, len(values)))
    return np.quantile(values[indices].mean(axis=1), [0.025, 0.975]).tolist()


def compare(x, y, *, higher_is_better=False, seed=BOOTSTRAP_SEED, samples=BOOTSTRAP_SAMPLES):
    """Raw delta and CI always x minus y; positive rank effect always favors x."""
    result = exact_signed_rank(x, y, higher_is_better=higher_is_better)
    raw = np.asarray(x, float) - np.asarray(y, float)
    return {**result, "mean_difference": float(raw.mean()),
            "ci": bootstrap_ci(raw, seed=seed, samples=samples)}
