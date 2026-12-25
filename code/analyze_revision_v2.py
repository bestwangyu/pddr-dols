"""Validate and analyze the v2 supplement without altering historical reports."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from pymoo.indicators.hv import HV
from pymoo.indicators.igd_plus import IGDPlus
from paper_statistics import ZERO_ATOL, compare, exact_signed_rank, holm_adjust

from metrics import NormalizationContext, build_normalization_context, nondominated_front, normalize_objectives
from revision_v2_common import (
    ROOT, SCHEMA, DATASETS, DATA_SEED, HISTORICAL_METHODS, REFERENCE,
    CONFIRMATION_DATASETS, digest, file_digest, load_json, load_source, validate_result, write_json,
)
from run_revision_v2 import make_manifest
from simple_baselines import SIMPLE_METHODS


POINT_METRICS = (
    "test_error", "test_margin_loss", "selected_count", "normalized_cost",
    "archived_additive_inference_seconds", "archived_additive_storage_bytes",
)
FRONT_METRICS = ("hypervolume", "igd_plus")
THEORETICAL = NormalizationContext(
    np.zeros(3), np.array([1.0, 1.0, 2.0]), np.array([1.0, 1.0, 2.0]), np.full(3, 1.1),
)


def compare_dataset_means(rows: list[dict], *, bootstrap_samples: int, seed: int) -> list[dict]:
    """Paired inference after optimizer means and equal outer-fold means."""
    result = []
    datasets = sorted({row["dataset"] for row in rows})
    by_key = {(row["dataset"], row["algorithm"]): row for row in rows}
    methods = sorted({row["algorithm"] for row in rows} - {REFERENCE})
    for metric in (*POINT_METRICS, *FRONT_METRICS):
        family = []
        for method in methods:
            # Full/single are downstream references, not competitive Pareto fronts.
            if metric in FRONT_METRICS and method in {"full_ensemble", "single_best"}:
                continue
            x = np.array([by_key[d, REFERENCE][metric] for d in datasets])
            y = np.array([by_key[d, method][metric] for d in datasets])
            comparison = compare(x, y, higher_is_better=metric == "hypervolume",
                                 seed=seed, samples=bootstrap_samples)
            comparison.update({
                "metric": metric, "reference": REFERENCE, "comparator": method,
                "mean_difference_reference_minus_comparator": comparison["mean_difference"],
                "bootstrap_95_percentile_ci": comparison["ci"],
                "bootstrap_samples": bootstrap_samples,
            })
            family.append(comparison)
        for row, adjusted in zip(family, holm_adjust([r["pvalue"] for r in family])):
            row["holm_pvalue"] = adjusted
            row["reject_at_0_05"] = adjusted < 0.05
        result.extend(family)
    return result


def cost_fields(row: dict, context: dict) -> dict:
    mask = np.asarray(row["best_mask"], dtype=bool)
    return {
        "normalized_cost": float(np.asarray(context["combined_costs"])[mask].sum() / context["cost_scale"]),
        "archived_additive_inference_seconds": float(np.asarray(context["inference_seconds"])[mask].sum()),
        "archived_additive_storage_bytes": int(np.asarray(context["storage_bytes"])[mask].sum()),
    }


def front_fields(front, exact, context: NormalizationContext) -> dict:
    raw = np.asarray(front, dtype=float)
    clean = nondominated_front(raw)
    reference = nondominated_front(np.asarray(exact, float))
    normalized = normalize_objectives(clean, context)
    normalized_exact = normalize_objectives(reference, context)
    # Explicit reference domination rule avoids silent HV clipping assumptions.
    within_reference = np.all(normalized < context.reference_point, axis=1)
    hv = float(HV(ref_point=context.reference_point).do(normalized[within_reference])) if within_reference.any() else 0.0
    covered = [bool(np.any(np.all(np.isclose(clean, point, atol=1e-12, rtol=1e-10), axis=1))) for point in reference]
    return {
        "hypervolume": hv, "igd_plus": float(IGDPlus(normalized_exact).do(normalized)),
        "front_size": int(len(clean)), "unique_input_points": int(len(np.unique(raw, axis=0))),
        "input_front_rows": int(len(raw)), "exact_front_recall": float(np.mean(covered)),
        "normalized_coordinate_min": float(normalized.min()), "normalized_coordinate_max": float(normalized.max()),
        "points_outside_reference": int(np.sum(~within_reference)),
    }


def average_rows(rows: list[dict], grouping: tuple[str, ...]) -> list[dict]:
    """Equal-weight aggregation with a group-size audit, no pseudo-replication."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in grouping)].append(row)
    numeric = (*POINT_METRICS, *FRONT_METRICS, "front_size", "exact_front_recall",
               "evaluation_count", "algorithm_runtime_seconds")
    output = []
    for key, values in sorted(grouped.items()):
        record = dict(zip(grouping, key))
        for field in numeric:
            entries = [row[field] for row in values if row.get(field) is not None]
            record[field] = float(np.mean(entries)) if entries else None
        record["averaged_records"] = len(values)
        output.append(record)
    return output


def analyze(output: Path, source: Path, *, bootstrap_samples: int = 20000, bootstrap_seed: int = 20260822) -> dict:
    if bootstrap_samples < 100:
        raise ValueError("at least 100 bootstrap resamples required")
    manifest = load_json(output / "manifest.json")
    protocol = manifest["protocol"]
    datasets, folds = tuple(protocol["datasets"]), tuple(protocol["folds"])
    current = make_manifest(source, datasets, folds)
    if manifest["signature"] != digest(protocol) or current["signature"] != manifest["signature"]:
        raise ValueError("manifest no longer matches source/code/runtime; do not mix revisions")
    report, instance_rows, fold_means = compute_analysis(
        output, source, manifest, bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed)
    write_analysis(output, report, instance_rows, fold_means)
    return report


def compute_analysis(output: Path, source: Path, manifest: dict, *,
                     bootstrap_samples: int = 20000, bootstrap_seed: int = 20260822):
    """Read from a verified generation or frozen archive, never write to it."""
    protocol = manifest["protocol"]
    datasets, folds = tuple(protocol["datasets"]), tuple(protocol["folds"])
    expected_files = {f"simple_{dataset}_fold_{fold}.json" for dataset in datasets for fold in folds}
    actual_files = {path.name for path in (output / "raw_data").glob("*.json")}
    if expected_files != actual_files:
        raise ValueError(f"raw coverage mismatch: missing={sorted(expected_files - actual_files)}, extra={sorted(actual_files - expected_files)}")
    instance_rows, normalizations, integrity = [], [], {}
    normalization_names = ("shared_fold_fronts", "fixed_objective_bounds")
    for dataset in datasets:
        historical = load_source(source, dataset)
        for fold in folds:
            old = [row for row in historical if row["fold"] == fold]
            context = old[0]["objective_context"]
            path = output / "raw_data" / f"simple_{dataset}_fold_{fold}.json"
            payload = load_json(path)
            validate_result(payload, manifest["signature"], dataset, fold, old[0]["objective_context_id"])
            if not payload["verification"]["all_four_prediction_label_hashes_match"]:
                raise ValueError("unverified prediction context")
            integrity[str(path.relative_to(output))] = file_digest(path)
            simple = payload["records"]
            exact = next(row for row in old if row["algorithm"] == "exact_pareto")
            stochastic = [row for row in old if row["algorithm"] != "exact_pareto"]
            frontier_sources = stochastic + [row for row in simple if row["algorithm"] == "greedy_forward"]
            fronts = {str(i): np.asarray(row["raw_front"], float) for i, row in enumerate(frontier_sources)}
            common = build_normalization_context({**fronts, "exact": np.asarray(exact["raw_front"], float)})
            for name, normalization in zip(normalization_names, (common, THEORETICAL)):
                normalizations.append({
                    "dataset": dataset, "fold": fold, "normalization": name,
                    **{field: getattr(normalization, field).tolist() for field in ("ideal", "nadir", "span", "reference_point")},
                })
                for row in stochastic + simple:
                    metrics = front_fields(row["raw_front"], exact["raw_front"], normalization) if row["algorithm"] not in {"full_ensemble", "single_best"} else {}
                    instance_rows.append({
                        "dataset": dataset, "fold": fold, "algorithm": row["algorithm"],
                        "normalization": name, "optimization_seed": row["optimization_seed"],
                        **{field: row[field] for field in ("test_error", "test_margin_loss", "selected_count", "evaluation_count", "algorithm_runtime_seconds")},
                        **cost_fields(row, context), **metrics,
                    })
    # Stochastic: mean five optimizers first; simple: one observation per fold.
    fold_means = average_rows(instance_rows, ("normalization", "dataset", "fold", "algorithm"))
    for row in fold_means:
        expected = 5 if row["algorithm"] in HISTORICAL_METHODS else 1
        if row["averaged_records"] != expected:
            raise ValueError("optimizer replicate coverage mismatch")
    dataset_means = average_rows(fold_means, ("normalization", "dataset", "algorithm"))
    if any(row["averaged_records"] != len(folds) for row in dataset_means):
        raise ValueError("outer-fold coverage mismatch")
    cohorts = {
        "all_datasets": set(datasets),
        "development": set(datasets) - set(CONFIRMATION_DATASETS),
        "independent_confirmation": set(datasets) & set(CONFIRMATION_DATASETS),
    }
    statistical_reports = {}
    complete_folds = set(folds) == set(range(5))
    for name in normalization_names:
        statistical_reports[name] = {}
        for cohort, selected in cohorts.items():
            values = [row for row in dataset_means if row["normalization"] == name and row["dataset"] in selected]
            statistical_reports[name][cohort] = {
                "datasets": sorted(selected), "n_datasets": len(selected),
                "comparisons": compare_dataset_means(values, bootstrap_samples=bootstrap_samples, seed=bootstrap_seed) if complete_folds and len(selected) >= 2 else [],
                "status": "computed" if complete_folds and len(selected) >= 2 else "not_inferred_from_smoke_or_single_dataset",
            }
    full = complete_folds and set(datasets) == set(DATASETS)
    report = {
        "schema": SCHEMA, "signature": manifest["signature"],
        "status": "SUPPLEMENT_V2_COMPLETE" if full else "SUPPLEMENT_V2_PARTIAL_SMOKE_COMPLETE",
        "status_means": "protocol and file completeness only; not a favorable scientific conclusion",
        "counts": {
            "datasets": len(datasets), "folds_per_dataset": len(folds),
            "raw_fold_files": len(expected_files), "new_deterministic_records": len(datasets) * len(folds) * 3,
            "historical_algorithm_records_used": len(datasets) * len(folds) * 20,
        },
        "reporting_rules": {
            "unit_of_inference": "dataset; mean optimizer seeds within fold, then equal means across folds",
            "test_selection": "validation objectives only; no test-label-based selection or stopping",
            "front_metrics": "greedy retained path versus historical search fronts; full/single excluded",
            "normalization": "all compared fronts recomputed in a shared fold context; old reports unchanged",
            "fixed_bounds": "error in [0,1], full-normalized cost in [0,1], margin loss in [0,2]; no sample-fitted anchors",
            "statistics": f"two-sided exact signed ranks; absolute differences <= {ZERO_ATOL} excluded, midranks for ties; Holm per metric/cohort/normalization",
            "bootstrap": "paired dataset percentile bootstrap of mean reference-minus-comparator; 95% CI",
            "cohorts": "first nine development datasets and five previously unused confirmation datasets are separate; pooled 14 are descriptive/supporting",
            "independence": "confirmation status is historical; all 14 have now been observed",
            "resources": "archived additive inference/storage proxies; no new end-to-end latency measurement",
            "search_budget": "simple methods use 1/12/78 calls, stochastic methods 2000; not an equal-budget search comparison",
            "runtime": "reported descriptively only; fresh simple caches versus historical shared caches preclude speedup claims",
            "multiplicity": "normalization sensitivity and subgroup analyses are supporting analyses, not independent replications",
        },
        "bootstrap_seed": bootstrap_seed, "normalizations": normalizations,
        "dataset_means": dataset_means, "statistics": statistical_reports,
        "artifact_sha256": integrity,
    }
    return report, instance_rows, fold_means


def write_analysis(output, report, instance_rows, fold_means):
    """Only for freshly generated runs matching the current code/runtime."""
    manifest = load_json(output / "manifest.json")
    statistical_reports = report["statistics"]
    normalization_names = tuple(statistical_reports)
    dataset_means = report["dataset_means"]
    write_json(output / "analysis.json", report)
    write_json(output / "instance_metrics.json", {"signature": manifest["signature"], "records": instance_rows})
    write_json(output / "fold_means.json", {"signature": manifest["signature"], "records": fold_means})
    with (output / "dataset_means.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dataset_means[0]))
        writer.writeheader()
        writer.writerows(dataset_means)
    lines = [report["status"], "Completeness only, not a quality or significance gate.",
             f"New deterministic records: {report['counts']['new_deterministic_records']}",
             "Full/single: downstream outcomes only; greedy: nondominated retained forward path.",
             "Costs reuse the verified historical vectors; natural budgets are 1/12/78, not 2000.",
             "Old reports are unchanged. Supplementary HV/IGD+ use the new documented common scales.",
             "Five confirmation datasets cannot attain a two-sided exact p<0.05 with only five nonzero pairs."]
    for normalization in normalization_names:
        for cohort, item in statistical_reports[normalization].items():
            lines.append(f"\n{normalization} / {cohort} / n={item['n_datasets']}: {item['status']}")
            for row in item["comparisons"]:
                lines.append(f"{row['metric']}: reference vs {row['comparator']}; W/T/L={row['wins']}/{row['ties']}/{row['losses']}; Holm p={row['holm_pvalue']:.6g}; mean(ref-comp)={row['mean_difference_reference_minus_comparator']:.6g}; CI={row['bootstrap_95_percentile_ci']}")
    (output / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    checksummed = [output / name for name in ("manifest.json", "analysis.json", "instance_metrics.json", "fold_means.json", "dataset_means.csv", "summary.txt")]
    checksummed += sorted((output / "raw_data").glob("*.json"))
    (output / "SHA256SUMS.txt").write_text("".join(f"{file_digest(path)}  {path.relative_to(output)}\n" for path in checksummed), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/revision_v2")
    parser.add_argument("--source", type=Path, default=ROOT / "data/general_14")
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260822)
    args = parser.parse_args()
    report = analyze(args.output, args.source, bootstrap_samples=args.bootstrap_samples, bootstrap_seed=args.bootstrap_seed)
    print(report["status"])
    print(report["counts"])
    print(f"Report: {args.output / 'analysis.json'}")


if __name__ == "__main__":
    main()
