"""Frozen protocol, archive integrity and validated resume for v2 supplements."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from batch_runner import _array_digest
from simple_baselines import SIMPLE_METHODS
from validate_p0_protocol import validate_p0_protocol


ROOT = Path(__file__).resolve().parents[1]
VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
SCHEMA = "pddr-dols-revision-supplement-v1"
DATASETS = (
    "iris", "wine", "breast_cancer", "banknote", "segment", "dry_bean", "magic",
    "spambase", "optdigits", "vehicle", "page_blocks", "letter", "semeion", "yeast",
)
CONFIRMATION_DATASETS = DATASETS[9:]
DATA_SEED = 20260820
OPTIMIZATION_SEEDS = tuple(range(20260820, 20260825))
HISTORICAL_METHODS = (
    "nsga2", "moead", "pddr_local_search_delete_only", "local_search_always_delete_only",
)
REFERENCE = "pddr_local_search_delete_only"
EXPECTED_COUNTS = {"full_ensemble": 1, "single_best": 12, "greedy_forward": 78}


def digest(value) -> str:
    """Hash canonical JSON, including costs and all provenance fields."""
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload) -> None:
    """Replace only the selected generated artifact, atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def source_path(source: Path, dataset: str) -> Path:
    return source / "raw_data" / f"joint_moead_{dataset}_seed_{DATA_SEED}.json"


def load_source(source: Path, dataset: str) -> list[dict]:
    """Refuse incomplete, mixed-context or changed-budget historical sources."""
    records = load_json(source_path(source, dataset))
    validate_p0_protocol(
        records, datasets=(dataset,), data_seed=DATA_SEED,
        optimization_seeds=OPTIMIZATION_SEEDS, algorithms=HISTORICAL_METHODS,
        n_splits=5, pop_size=40, n_gen=50,
    )
    for record in records:
        if digest(record["objective_context"]) != record["objective_context_id"]:
            raise ValueError(f"invalid objective context: {dataset} fold {record['fold']}")
        if len(record["objective_context"]["classifier_names"]) != 12:
            raise ValueError("supplement requires the frozen 12-classifier pool")
    return records


def verify_predictions(context: dict, names, val_predictions, val_labels,
                       test_predictions, test_labels) -> None:
    """Prove identical predictions/labels before reusing historical costs."""
    if list(names) != context["classifier_names"]:
        raise ValueError("classifier order differs from historical objective context")
    for field, array in (
        ("validation_predictions", val_predictions), ("validation_labels", val_labels),
        ("test_predictions", test_predictions), ("test_labels", test_labels),
    ):
        if _array_digest(array) != context[field + "_sha256"]:
            raise ValueError(
                f"{field} hash mismatch; historical comparison refused. "
                "Check dataset cache, Python/scikit-learn versions and thread settings. "
                "Do not edit hashes or combine different objective contexts."
            )
    expected_shapes = ((12, len(val_labels)), (12, len(test_labels)))
    if (val_predictions.shape, test_predictions.shape) != expected_shapes:
        raise ValueError("prediction cache shape mismatch")


def validate_result(payload: dict, signature: str, dataset: str, fold: int,
                    context_id: str) -> None:
    """Do not skip an existing result merely because its filename exists."""
    if payload.get("signature") != signature or payload.get("schema") != SCHEMA:
        raise ValueError("supplement result signature/schema mismatch; use a new output directory")
    if payload.get("content_sha256") != digest(payload.get("records")):
        raise ValueError("supplement result content checksum mismatch")
    records = payload.get("records", [])
    if len(records) != 3 or {r.get("algorithm") for r in records} != set(SIMPLE_METHODS):
        raise ValueError("supplement result has incomplete/duplicate baseline coverage")
    for row in records:
        if (row.get("dataset"), row.get("fold"), row.get("seed")) != (dataset, fold, DATA_SEED):
            raise ValueError("supplement result fold/dataset mismatch")
        if row.get("objective_context_id") != context_id or row.get("optimization_seed") is not None:
            raise ValueError("supplement context mismatch or duplicated deterministic seed")
        for field in ("evaluation_count", "unique_evaluation_count"):
            if row.get(field) != EXPECTED_COUNTS[row["algorithm"]]:
                raise ValueError(f"unexpected {field} for {row['algorithm']}")
        masks = np.asarray(row["raw_masks"])
        front = np.asarray(row["raw_front"], dtype=float)
        best = np.asarray(row["best_mask"])
        if masks.ndim != 2 or masks.shape[1] != 12 or len(masks) == 0:
            raise ValueError("invalid supplement front masks")
        if front.shape != (len(masks), 3) or not np.isfinite(front).all():
            raise ValueError("invalid supplement front objectives")
        if not np.isin(masks, [0, 1]).all() or np.any(masks.sum(axis=1) == 0):
            raise ValueError("invalid/empty supplement binary subset")
        if best.shape != (12,) or not np.isin(best, [0, 1]).all() or best.sum() != row["selected_count"]:
            raise ValueError("invalid representative subset")
        if not np.any(np.all(masks == best, axis=1)):
            raise ValueError("representative must be on the reported front")
        for field in ("test_error", "test_margin_loss", "algorithm_runtime_seconds"):
            if not np.isfinite(row[field]) or row[field] < 0:
                raise ValueError(f"invalid {field}")
