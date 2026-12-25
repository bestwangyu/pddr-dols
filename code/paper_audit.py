"""Reconcile logged injections and the separate timing experiment."""

from collections import Counter
from itertools import product

import numpy as np

from batch_runner import LOCAL_SEARCH_PARAMETERS
from paper_domain import DOMAIN_SOURCE
from paper_inputs import SOURCE
from paper_statistics import ZERO_ATOL, bootstrap_ci
from revision_v2_common import DATASETS, DATA_SEED, REFERENCE, ROOT, load_json, load_source

ALWAYS = "local_search_always_delete_only"
TIMING_DATASETS = ("banknote", "wine", "dry_bean", "segment")
TIMING_METHODS = ("nsga2", REFERENCE, ALWAYS)
DIAGNOSTICS = ("injected_candidates", "optimizer_seconds", "successful_injection_generations")


def audit_events(row):
    """Events with zero injection were never logged and cannot be reconstructed."""
    mode = "pddr" if row["algorithm"] == REFERENCE else "always"
    log = row["search_diagnostics"]
    events = log["events"]
    generations = [e["generation"] for e in events]
    if (log["trigger_mode"] != mode or log["allowed_operations"] != ["delete"]
            or generations != sorted(set(generations)) or not set(generations) <= set(range(2, 51))
            or len(events) != log["trigger_count"]):
        raise ValueError("inconsistent injection generations")
    counts, total = Counter(), 0
    for e in events:
        injected = e["injected_candidates"]
        if (e["trigger_mode"] != mode or e["requested_candidates"] != 20 or not 1 <= injected <= 20
                or e["operation_counts"] != {"add": 0, "delete": injected, "swap": 0}):
            raise ValueError("inconsistent injection event")
        reasons = []
        if e["pddr_unique_ratio"] <= 0.25:
            reasons.append("pddr_degeneracy")
        if e["objective_unique_ratio"] <= 0.40:
            reasons.append("objective_degeneracy")
        if e["stagnant_generations"] >= 4:
            reasons.append("stagnation")
        if mode == "always":
            reasons = ["always_on"]
        if not reasons or e["reasons"] != reasons:
            raise ValueError("logged reasons disagree with frozen thresholds")
        counts.update(reasons)
        total += injected
    if (total != log["local_candidate_count"] or counts != Counter(log["reason_counts"])
            or log["operation_counts"] != {"add": 0, "delete": total, "swap": 0}):
        raise ValueError("injection totals disagree")
    return {"injected_candidates": total, "successful_injection_generations": len(events),
            "optimizer_seconds": row["algorithm_runtime_seconds"]}


def compare_contexts(main, domain):
    fields = ("validation_predictions", "validation_labels", "test_predictions", "test_labels")
    if not all(main[f + "_sha256"] == domain[f + "_sha256"] for f in fields):
        raise ValueError("main and domain predictions or labels differ")
    result = {key + "_equal": main[key] == domain[key] for key in
              ("classifier_names", "storage_bytes", "inference_seconds", "combined_costs")}
    if not result["classifier_names_equal"] or not result["storage_bytes_equal"]:
        raise ValueError("classifier order or model sizes differ")
    return {"four_array_hashes_equal": True, **result}


def audit_searches():
    if LOCAL_SEARCH_PARAMETERS[REFERENCE] != {
        "trigger_mode": "pddr", "allowed_operations": ("delete",), "local_fraction": 0.5,
        "pddr_unique_threshold": 0.25, "objective_unique_threshold": 0.4, "stagnation_patience": 4,
    }:
        raise ValueError("frozen PDDR-DOLS configuration changed")
    domain = {(r["dataset"], r["fold"]): r["objective_context"]
              for r in load_json(ROOT / DOMAIN_SOURCE) if r["algorithm"] == "exact_pep_native"}
    contexts, runs, means = [], [], {}
    for d in DATASETS:
        records = load_source(SOURCE, d)
        for row in records:
            if row["algorithm"] == "exact_pareto":
                f = row["fold"]
                contexts.append({"dataset": d, "fold": f,
                                 **compare_contexts(row["objective_context"], domain[d, f])})
        for a in (REFERENCE, ALWAYS):
            selected = [{**{k: r[k] for k in ("dataset", "fold", "optimization_seed", "algorithm")},
                         **audit_events(r)} for r in records if r["algorithm"] == a]
            if len(selected) != 25:
                raise ValueError("incomplete search diagnostics")
            runs.extend(selected)
            means[d, a] = {m: float(np.mean([r[m] for r in selected])) for m in DIAGNOSTICS}
    table = []
    for m in DIAGNOSTICS:
        x, y = (np.array([means[d, a][m] for d in DATASETS]) for a in (REFERENCE, ALWAYS))
        if not np.all(y > 0):
            raise ValueError("undefined relative reduction")
        reduction = 100 * (1 - x/y)
        lo, hi = bootstrap_ci(reduction, seed=20260824)
        table.append({"metric": m, "always_mean": float(y.mean()), "pddr_mean": float(x.mean()),
                      "reduction_percent": float(reduction.mean()), "ci_low_percent": lo,
                      "ci_high_percent": hi, "datasets_reduced": int(np.sum(y-x > ZERO_ATOL))})
    return {"table6": table, "runs": runs, "contexts": contexts,
            "totals": {key: sum(r[key] for r in contexts) for key in list(contexts[0])[2:]},
            "events": sum(r["successful_injection_generations"] for r in runs)}


def audit_timing():
    payload = load_json(ROOT / "data/resource_retest/resource_measurements.json")
    records = payload["records"]
    base = ("classifier_pool_training", "exact_pareto")
    expected = set(product(TIMING_DATASETS, range(5), range(5), (*base, *TIMING_METHODS)))
    indexed, contexts, results = {}, {}, {}
    for row in records:
        d, f, i = row["dataset"], row["fold"], row["resource_repeat"]
        m = row["algorithm"] if row["component"] == "algorithm_optimization" else row["component"]
        key = d, f, i, m
        if key not in expected or key in indexed or not 0 < row["runtime_seconds"] < np.inf:
            raise ValueError(f"invalid timing record: {key}")
        indexed[key] = row["runtime_seconds"]
        if m in TIMING_METHODS and (row["evaluation_count"] != 2000 or row["optimization_seed"] != DATA_SEED):
            raise ValueError("retest protocol mismatch")
        if m == "exact_pareto" and row["evaluated_subsets"] != 4095:
            raise ValueError("incomplete timing enumeration")
        if m != "classifier_pool_training":
            cid = row["objective_context_digest"]
            if contexts.setdefault((d,f), cid) != cid:
                raise ValueError("timing context changed")
        code = row.get("result_digest", row.get("prediction_digest"))
        if not code or results.setdefault((d,f,m), code) != code:
            raise ValueError("timing repeats changed results")
    if indexed.keys() != expected:
        raise ValueError("timing grid incomplete")
    folds, summaries = [], []
    for d in TIMING_DATASETS:
        paired = []
        for f in range(5):
            means = {m: float(np.mean([indexed[d,f,i,m] for i in range(5)])) for m in TIMING_METHODS}
            means["pddr_minus_always_seconds"] = means[REFERENCE] - means[ALWAYS]
            folds.append({"dataset": d, "fold": f, **means})
            paired.append(means)
        summaries.append({"dataset": d, **{m: float(np.mean([r[m] for r in paired])) for m in means},
                          "faster_folds": sum(r["pddr_minus_always_seconds"] < 0 for r in paired)})
    return {"n_records": len(records), "folds": folds, "descriptive": summaries}
