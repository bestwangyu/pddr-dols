"""Transform paired source observations into tables without display rounding."""

import numpy as np

from paper_audit import ALWAYS
from paper_statistics import bootstrap_ci
from revision_v2_common import DATASETS, CONFIRMATION_DATASETS, REFERENCE
from statistics_analysis import friedman_test

SHARED = "shared_fold_fronts"
FIXED = "fixed_objective_bounds"
BASELINES = ("nsga2", "moead")
METHODS = (REFERENCE, *BASELINES, ALWAYS, "greedy_forward", "single_best", "full_ensemble")
ENDPOINTS = ("igd_plus", "hypervolume", "test_error")
COSTS = ("selected_count", "archived_additive_inference_seconds",
         "archived_additive_storage_bytes", "normalized_cost")


def paired_columns(row):
    """One numeric column per interval endpoint in CSV."""
    return {**{k: v for k, v in row.items() if k not in
               ("ci", "bootstrap_95_percentile_ci", "mean_difference_reference_minus_comparator")},
            "ci_low": row["ci"][0], "ci_high": row["ci"][1]}


def main_tables(report):
    by = {(r["normalization"], r["dataset"], r["algorithm"]): r for r in report["dataset_means"]}

    def vector(a, m, scale=SHARED):
        return np.array([by[scale, d, a][m] for d in DATASETS], float)

    def mean(a, m, scale=SHARED):
        return float(vector(a, m, scale).mean())

    paired = [{"normalization": scale, "cohort": cohort, **paired_columns(c)}
              for scale, groups in report["statistics"].items()
              for cohort, group in groups.items() for c in group["comparisons"]]
    focal = {(r["metric"], r["comparator"]): r for r in paired
             if r["normalization"] == SHARED and r["cohort"] == "all_datasets"}
    table2, table3 = [], []
    for m in ENDPOINTS:
        scores = {a: vector(a, m) for a in METHODS[:3]}
        test = friedman_test(np.column_stack(list(scores.values())))
        table2.append({"metric": m, **{a: float(v.mean()) for a, v in scores.items()},
                       "friedman_statistic": test["statistic"], "friedman_pvalue": test["pvalue"]})
        table3.extend(focal[m, a] for a in BASELINES)

    table4, figure2 = [], []
    for d in DATASETS:
        group = "historical_confirmation" if d in CONFIRMATION_DATASETS else "development"
        row = {"dataset": d, "group": group}
        for m in ENDPOINTS[:2]:
            for a in BASELINES:
                delta = by[SHARED, d, REFERENCE][m] - by[SHARED, d, a][m]
                gain = -delta if m == "igd_plus" else delta
                row[f"{m}_gain_vs_{a}"] = gain
                figure2.append({"dataset": d, "group": group, "metric": m, "baseline": a,
                                "paired_improvement": gain})
        table4.append(row)

    costs = []
    for a in ("nsga2", "full_ensemble"):
        for m in COSTS:
            y = vector(a, m)
            if not np.all(y > 0):
                raise ValueError("nonpositive denominator in cost reduction")
            pct = 100 * (1 - vector(REFERENCE, m) / y)
            lo, hi = bootstrap_ci(pct)
            factor = 1e6 if m.endswith("_bytes") else 1
            costs.append({"metric": m.replace("_bytes", "_MB"), "comparator": a,
                          **{method: mean(method, m)/factor for method in (*METHODS[:3], "full_ensemble")},
                          "reduction_percent": float(pct.mean()), "ci_low_percent": lo,
                          "ci_high_percent": hi, "holm_pvalue_raw_endpoint": focal[m,a]["holm_pvalue"]})

    table8, table9 = [], []
    for a in METHODS:
        single_point = a in ("single_best", "full_ensemble")
        table8.append({"algorithm": a, "evaluation_calls": int(mean(a, "evaluation_count")),
                       "test_error_percent": 100*mean(a, "test_error"),
                       "normalized_cost": mean(a, "normalized_cost"), "selected_count": mean(a, "selected_count"),
                       "exact_front_recall_percent": None if single_point else 100*mean(a, "exact_front_recall")})
        if not single_point:
            table9.append({"algorithm": a, **{f"{m}_{s}": mean(a, m, s)
                           for m in ENDPOINTS[:2] for s in (SHARED, FIXED)}})
    return {"table2": table2, "table3": table3, "table4": table4, "figure2": figure2,
            "table5": costs[:4], "table8": table8, "table9": table9,
            "paired_main": paired, "relative_costs": costs, "dataset_main": report["dataset_means"]}
