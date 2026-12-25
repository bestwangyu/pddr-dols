"""Run simple baselines against hash-verified historical prediction contexts."""

from __future__ import annotations

import argparse
from importlib.metadata import version
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
from sklearn.base import clone

from batch_runner import _select_specs
from data_loader import load_experiment_dataset, make_fold_split, make_outer_splits
from ensemble_pruning import EnsembleEvaluator
from revision_v2_common import (
    ROOT, VERSION, SCHEMA, DATASETS, DATA_SEED, OPTIMIZATION_SEEDS,
    digest, file_digest, load_json, load_source, source_path, validate_result,
    verify_predictions, write_json,
)
from simple_baselines import SIMPLE_METHODS, SIMPLE_NAMES, SELECTION_RULE, run_simple_baseline


def make_manifest(source: Path, datasets: tuple[str, ...], folds: tuple[int, ...]) -> dict:
    """Freeze code, source data and selection before any new results exist."""
    code_paths = [p for p in sorted((ROOT / "code").glob("*.py")) if not p.name.startswith("test_")]
    code_paths += [ROOT / "VERSION", ROOT / "requirements.txt", ROOT / "scripts/run_revision_v2.sh"]
    protocol = {
        "schema": SCHEMA, "software_version": VERSION,
        "datasets": list(datasets), "folds": list(folds), "data_seed": DATA_SEED,
        "historical_optimization_seeds": list(OPTIMIZATION_SEEDS),
        "outer_splits": 5, "validation_fraction": 0.2, "pool_size": 12,
        "simple_methods": list(SIMPLE_METHODS), "selection_rule": SELECTION_RULE,
        "greedy_front": "nondominated retained forward-path points; rejected trials excluded",
        "deterministic_repetitions": 1,
        "cost_policy": "reuse historical per-fold vectors only after all four array hashes match",
        "front_normalization": "shared fold context over all five-seed historical fronts, greedy path front and exact front",
        "sensitivity_normalization": {"ideal": [0, 0, 0], "span": [1, 1, 2], "reference_point": [1.1, 1.1, 1.1]},
        "budget_policy": "natural evaluation counts (1/12/78); not matched to 2000",
        "source_sha256": {dataset: file_digest(source_path(source, dataset)) for dataset in datasets},
        "code_sha256": {str(path.relative_to(ROOT)): file_digest(path) for path in code_paths},
        "runtime_versions": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "scipy", "scikit-learn", "pymoo", "ucimlrepo")},
        },
    }
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=False)
    return {
        "signature": digest(protocol), "protocol": protocol,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_directory": str(source.resolve()),
        "git_head_at_start": git.stdout.strip() if git.returncode == 0 else None,
        "environment": {"platform": platform.platform(), "processor": platform.processor()},
    }


def ensure_manifest(path: Path, manifest: dict) -> dict:
    """Resuming requires the same inputs/protocol/code; never relabel old files."""
    if path.exists():
        existing = load_json(path)
        if existing.get("signature") != manifest["signature"] or digest(existing["protocol"]) != manifest["signature"]:
            raise ValueError("manifest differs from code/source/protocol; choose a new --output directory")
        return existing
    write_json(path, manifest)
    return manifest


def prediction_arrays(split, context: dict, fold: int, path: Path, signature: str):
    """Train once per fold or use an independently hash-verified local cache.

    No new timing/storage measurement enters the historical cost objective.
    Serialized trained models are not needed in this supplementary experiment.
    """
    specs = _select_specs(12, DATA_SEED + fold)
    names = [spec.name for spec in specs]
    started = time.perf_counter()
    if path.exists():
        with np.load(path, allow_pickle=False) as cached:
            if str(cached["signature"].item()) != signature:
                raise ValueError("prediction cache signature mismatch")
            arrays = tuple(np.asarray(cached[key]) for key in ("validation_predictions", "validation_labels", "test_predictions", "test_labels"))
        if not np.array_equal(arrays[1], split.y_val) or not np.array_equal(arrays[3], split.y_test):
            raise ValueError("prediction cache labels do not match reconstructed split")
        reused = True
    else:
        val_predictions, test_predictions = [], []
        for spec in specs:
            model = clone(spec.estimator)
            model.fit(split.x_train, split.y_train)
            val_predictions.append(model.predict(split.x_val))
            test_predictions.append(model.predict(split.x_test))
        arrays = (np.vstack(val_predictions), split.y_val, np.vstack(test_predictions), split.y_test)
        reused = False
    verify_predictions(context, names, *arrays)
    if not reused:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".npz.tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle, signature=np.asarray(signature),
                validation_predictions=arrays[0], validation_labels=arrays[1],
                test_predictions=arrays[2], test_labels=arrays[3],
            )
        temporary.replace(path)
    return arrays, {"reused_prediction_cache": reused, "prediction_preparation_seconds": time.perf_counter() - started}


def verify_historical_outcomes(records: list[dict], validation: EnsembleEvaluator,
                               test: EnsembleEvaluator) -> int:
    """Check archived fronts and representative test outcomes in the rebuilt pool."""
    checked = 0
    for row in records:
        masks = row.get("raw_masks", row.get("pareto_masks"))
        for mask, expected in zip(masks, row["raw_front"]):
            actual = validation.evaluate_objectives(mask)
            if not np.allclose(actual, expected, atol=1e-12, rtol=1e-10):
                raise ValueError("historical front cannot be reproduced in verified prediction context")
            checked += 1
        if row["algorithm"] != "exact_pareto":
            actual = test.evaluate(row["best_mask"])
            if not np.isclose(actual.validation_error, row["test_error"], atol=1e-12) or not np.isclose(actual.margin_loss, row["test_margin_loss"], atol=1e-12):
                raise ValueError("historical representative test outcomes mismatch")
    return checked


def run_fold(dataset: str, fold: int, fold_rows: list[dict], arrays: tuple,
             signature: str, preparation: dict) -> dict:
    """Select each method from validation data before evaluating its test point."""
    source = fold_rows[0]
    context = source["objective_context"]
    costs = np.asarray(context["combined_costs"], dtype=float)
    scale = float(context["cost_scale"])
    test = EnsembleEvaluator(arrays[2], arrays[3], costs, cost_scale=scale)
    historical_checks = verify_historical_outcomes(
        fold_rows, EnsembleEvaluator(arrays[0], arrays[1], costs, cost_scale=scale), test,
    )
    records = []
    for algorithm in SIMPLE_METHODS:
        # A fresh validation evaluator gives each baseline a cold subset cache.
        validation = EnsembleEvaluator(arrays[0], arrays[1], costs, cost_scale=scale)
        selected = run_simple_baseline(validation, algorithm)
        tested = test.evaluate(selected.best_mask)
        record = {
            "dataset": dataset, "seed": DATA_SEED, "fold": fold, "optimization_seed": None,
            "algorithm": algorithm, "method_name": SIMPLE_NAMES[algorithm],
            "algorithm_parameters": {"selection_rule": SELECTION_RULE, "replacement": False, "deterministic": True},
            "split_sizes": source["split_sizes"], "n_objectives": 3,
            "raw_front": selected.front_objectives.tolist(), "raw_masks": selected.front_masks.astype(int).tolist(),
            "path_objectives": selected.path_objectives.tolist(), "path_masks": selected.path_masks.astype(int).tolist(),
            "best_mask": selected.best_mask.astype(int).tolist(),
            "best_validation_objectives": selected.best_objectives.tolist(),
            "test_error": tested.validation_error, "test_margin_loss": tested.margin_loss,
            "selected_count": int(selected.best_mask.sum()),
            "evaluation_count": selected.evaluation_count, "unique_evaluation_count": selected.unique_evaluation_count,
            "algorithm_runtime_seconds": selected.runtime_seconds,
            "front_metrics_applicable": algorithm == "greedy_forward",
            "objective_context_id": source["objective_context_id"],
        }
        records.append(record)
    payload = {
        "schema": SCHEMA, "signature": signature, "records": records,
        "content_sha256": digest(records), "software_version": VERSION,
        "verification": {
            "all_four_prediction_label_hashes_match": True,
            "historical_front_points_checked": historical_checks,
            "historical_representative_test_results_match": True,
            **preparation,
        },
    }
    validate_result(payload, signature, dataset, fold, source["objective_context_id"])
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--folds", default="0,1,2,3,4", help="smoke: 0; formal: all five")
    parser.add_argument("--source", type=Path, default=ROOT / "data/general_14")
    parser.add_argument("--data-home", type=Path, default=Path(os.environ.get("SCIKIT_LEARN_DATA", ROOT / "data/cache")))
    parser.add_argument("--output", type=Path, default=ROOT / "results/revision_v2")
    args = parser.parse_args()
    datasets = tuple(value.strip() for value in args.datasets.split(",") if value.strip())
    folds = tuple(int(value) for value in args.folds.split(","))
    if not datasets or len(set(datasets)) != len(datasets) or set(datasets) - set(DATASETS):
        parser.error("datasets must be unique names from the frozen 14-dataset design")
    if not folds or len(set(folds)) != len(folds) or set(folds) - set(range(5)):
        parser.error("folds must be unique integers in 0..4")
    manifest = ensure_manifest(args.output / "manifest.json", make_manifest(args.source, datasets, folds))
    signature = manifest["signature"]
    for dataset in datasets:
        source = load_source(args.source, dataset)
        pending = []
        for fold in folds:
            fold_rows = [row for row in source if row["fold"] == fold]
            destination = args.output / "raw_data" / f"simple_{dataset}_fold_{fold}.json"
            if destination.exists():
                validate_result(load_json(destination), signature, dataset, fold, fold_rows[0]["objective_context_id"])
                print(f"VERIFIED_SKIP {dataset} fold={fold}", flush=True)
            else:
                pending.append((fold, fold_rows, destination))
        if not pending:
            continue
        print(f"LOAD {dataset}", flush=True)
        bundle = load_experiment_dataset(dataset, data_home=str(args.data_home))
        outer = make_outer_splits(bundle.features, bundle.labels, n_splits=5, random_state=DATA_SEED)
        for fold, fold_rows, destination in pending:
            print(f"START {dataset} fold={fold}: reconstruct 12 classifiers and verify hashes", flush=True)
            split = make_fold_split(bundle.features, bundle.labels, *outer[fold], val_size=0.2, random_state=DATA_SEED + fold)
            arrays, preparation = prediction_arrays(
                split, fold_rows[0]["objective_context"], fold,
                args.output / "predictions" / f"{dataset}_fold_{fold}.npz", signature,
            )
            result = run_fold(dataset, fold, fold_rows, arrays, signature, preparation)
            write_json(destination, result)
            print(f"DONE {dataset} fold={fold}: 3 baselines, evaluations=1/12/78, hashes=PASS", flush=True)
    print(f"SUPPLEMENT_RUN_COMPLETE output={args.output}", flush=True)


if __name__ == "__main__":
    main()
