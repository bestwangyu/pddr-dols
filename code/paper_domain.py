"""Rebuild the independently timed domain experiment from frozen raw records.

analyze_domain(repository_root) returns display-ready flat row lists at
table7 (3 rows), figure3 (126 rows), figure4 (28 rows), plus comparisons,
dataset_means, integrity and protocol. Deltas in table7 and comparisons
are candidate minus NSGA-II; figure3 uses the opposite sign (gain).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from analyze_native_exact import PAIRING, analyze_native_exact
from metrics import nondominated_front
from paper_statistics import compare, holm_adjust
from revision_v2_common import (
    DATASETS, DATA_SEED, OPTIMIZATION_SEEDS, REFERENCE, digest, load_json,
)
from statistics_analysis import friedman_test


DOMAIN_SOURCE = Path("data/domain_14/raw_data/joint_domain_baseline_extension_14_mdep_fixed_seed_20260820.json")
BUDGETS = {"pep_paper": 1976, "mdep_paper": 2000, "nsga2": 2000, REFERENCE: 2000}
METRICS = ("test_error", "selected_count", "algorithm_runtime_seconds")
FOLDS = range(5)


def validate_domain(records: list[dict]) -> dict:
    """Require a complete, unique, within-batch paired factorial design."""
    expected = {
        (dataset, fold, algorithm, seed)
        for dataset in DATASETS for fold in FOLDS
        for algorithm in (*BUDGETS, *PAIRING)
        for seed in ((None,) if algorithm in PAIRING else OPTIMIZATION_SEEDS)
    }
    indexed = {}
    contexts = {}
    for row in records:
        method = row["algorithm"]
        outer = row["dataset"], row["fold"]
        key = (*outer, method, row["optimization_seed"])
        if key in indexed:
            raise ValueError(f"duplicate domain key: {key}")
        if row["seed"] != DATA_SEED or key not in expected:
            raise ValueError(f"unexpected domain key or split seed: {key}")
        indexed[key] = row
        context = row["objective_context"]
        signature = digest(context)
        if (signature != row["objective_context_id"] or len(context["classifier_names"]) != 12
                or contexts.setdefault(outer, signature) != signature):
            raise ValueError(f"invalid or mixed domain context: {key}")

        exact = method in PAIRING
        width = 2 if method in ("pep_paper", "exact_pep_native") else 3
        front = np.asarray(row["raw_front"], dtype=float)
        masks = np.asarray(row["pareto_masks" if exact else "raw_masks"])
        if (row["n_objectives"] != width or front.ndim != 2 or not len(front)
                or front.shape[1] != width or not np.isfinite(front).all()
                or masks.shape != (len(front), 12) or not np.isin(masks, [0, 1]).all()
                or np.any(masks.sum(axis=1) == 0)):
            raise ValueError(f"invalid domain front or masks: {key}")
        if (exact or method in ("pep_paper", "mdep_paper")) and not np.allclose(
                front[:, -1], masks.mean(axis=1), atol=1e-12, rtol=0):
            raise ValueError(f"native ensemble-size mismatch: {key}")
        if exact:
            if (row["evaluated_subsets"] != 4095 or len(nondominated_front(front)) != len(front)
                    or row["algorithm_parameters"]["objective_definition"] != PAIRING[method][1]):
                raise ValueError(f"invalid domain exact reference: {key}")
            continue

        if row["evaluation_count"] != BUDGETS[method]:
            raise ValueError(f"incorrect domain budget: {key}")
        if method == "pep_paper":
            stats = row["pep_search_stats"]
            if (stats["iterations"], stats["objective_evaluations"], stats["vds_evaluations"]) != (25, 1976, 1950):
                raise ValueError(f"PEP accounting mismatch: {key}")
        if (method == "mdep_paper" and
                row["algorithm_parameters"].get("initialization_policy") != "retain_non_dominated_singletons"):
            raise ValueError(f"incorrect MDEP initialization: {key}")
        best = np.asarray(row["best_mask"])
        if (best.shape != (12,) or best.sum() != row["selected_count"]
                or not np.any(np.all(masks == best, axis=1))
                or not 0 <= row["test_error"] <= 1
                or not np.isfinite(row["algorithm_runtime_seconds"])
                or row["algorithm_runtime_seconds"] < 0):
            raise ValueError(f"invalid domain representative or outcome: {key}")
    if missing := expected.difference(indexed):
        raise ValueError(f"missing {len(missing)} domain records, e.g. {min(missing)}")
    return indexed


def analyze_domain(root: Path) -> dict:
    """Compute the manuscript's Table 7 and Figures 3 and 4, without training."""
    records = load_json(root / DOMAIN_SOURCE)
    indexed = validate_domain(records)
    means = {}
    for ds in DATASETS:
        for method in BUDGETS:
            # Preserve the fold hierarchy even though all folds have five runs.
            means[ds, method] = {
                metric: float(np.mean([
                    np.mean([indexed[ds, f, method, seed][metric] for seed in OPTIMIZATION_SEEDS])
                    for f in FOLDS
                ])) for metric in METRICS
            }

    table7, comparisons, figure3 = [], [], []
    for metric in METRICS:
        scores = {m: np.array([means[ds, m][metric] for ds in DATASETS]) for m in BUDGETS}
        omnibus = friedman_test(np.column_stack(list(scores.values())))
        family = []
        for method, values in scores.items():
            if method == "nsga2":
                continue
            paired = compare(values, scores["nsga2"], higher_is_better=False)
            effect = paired.pop("rank_biserial_favors_reference")
            family.append({
                "metric": metric, "algorithm": method, "comparator": "nsga2",
                "rank_biserial_favors_algorithm": effect, **paired,
            })
            for ds, gain in zip(DATASETS, scores["nsga2"] - values):
                figure3.append({"dataset": ds, "metric": metric, "algorithm": method,
                                "nsga2_minus_algorithm": float(gain)})
        for row, adj in zip(family, holm_adjust([r["pvalue"] for r in family])):
            row["holm_pvalue"] = adj
        comparisons.extend(family)
        focal = next(r for r in family if r["algorithm"] == REFERENCE)
        table7.append({
            "metric": metric,
            **{method: float(values.mean()) for method, values in scores.items()},
            "friedman_statistic": omnibus["statistic"], "friedman_pvalue": omnibus["pvalue"],
            "pddr_minus_nsga2": focal["mean_difference"],
            "ci_low": focal["ci"][0], "ci_high": focal["ci"][1],
            **{name: focal[name] for name in ("wins", "ties", "losses", "pvalue", "holm_pvalue")},
        })

    # Each native normalization includes only its own exact front and five
    # matching runs within the fold. It must not include the other method.
    native = analyze_native_exact(records)
    if not native["integrity"]["all_finite"] or native["integrity"]["native_metric_records"] != 700:
        raise ValueError("invalid or incomplete domain native metrics")
    summary = {(r["dataset"], r["algorithm"]): r for r in native["summary"]}
    figure4 = [summary[ds, method] for ds in DATASETS for method, _ in PAIRING.values()]
    return {
        "protocol": {
            "source": DOMAIN_SOURCE.as_posix(),
            "inference_unit": "dataset; mean of five fold means over five optimizer seeds",
            "evaluation_counts": BUDGETS.copy(),
            "holm_family": "three methods versus NSGA-II within each downstream metric",
            "direction": "delta = algorithm - NSGA-II; positive rank effect favors algorithm",
            "figure3": "NSGA-II minus algorithm; positive favors algorithm; runtime descriptive",
            "native": native["protocol"],
        },
        "integrity": {
            "raw_records": len(records), "searches": len(records) - len(DATASETS) * len(FOLDS) * len(PAIRING),
            "native_exact_fronts": len(DATASETS) * len(FOLDS) * len(PAIRING),
            **native["integrity"],
        },
        "dataset_means": [{"dataset": ds, "algorithm": m, **values}
                          for (ds, m), values in means.items()],
        "comparisons": comparisons, "table7": table7, "figure3": figure3, "figure4": figure4,
    }
