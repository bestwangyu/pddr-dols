"""Authenticate frozen inputs separately from the current analysis code."""

from pathlib import Path
import shutil

from revision_v2_common import (
    ROOT, DATASETS, digest, file_digest, load_json, source_path, write_json,
)

ORIGINAL = ROOT / "results/revision_v2"
ARCHIVE = ROOT / "data/revision_v2"
SOURCE = ROOT / "data/general_14"
SIGNATURE = "704dc9400e0ee0abae1a395406cdd013cc7488eaa92ebe5d892c3494604f45fe"
SUMS_SHA = "c2fde31323745e72d16c86e7930b3ac0fdc5821eddc9a738073c901a701df332"
EXTRA_INPUTS = {
    "data/domain_14/raw_data/joint_domain_baseline_extension_14_mdep_fixed_seed_20260820.json":
        "dedbca65ca55f8a99270aa266cebabe61a1be5538c4eb797fcee65ba9f3ff56f",
    "data/resource_retest/resource_measurements.json":
        "b8a7077f72b9b33605afd95df9fd0fb182fcd5370aaf0c487bbfd6da51ac1858",
}


def check(path: Path, expected: str):
    if not path.is_file() or file_digest(path) != expected:
        raise ValueError(f"missing or changed frozen input: {path.name}")


def verify(folder: Path, *, original=False):
    """The legacy list authenticates raw bytes. Only the protocol is exported."""
    listing = folder / ("SHA256SUMS.txt" if original else "original_checksums.txt")
    check(listing, SUMS_SHA)
    raw = set()
    for line in listing.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        if name.startswith("raw_data/"):
            raw.add(name)
        if original or name.startswith("raw_data/"):
            check(folder / name, expected)
    expected_files = {f"raw_data/simple_{d}_fold_{f}.json" for d in DATASETS for f in range(5)}
    if raw != expected_files or {p.name for p in (folder/"raw_data").glob("*.json")} != {Path(n).name for n in raw}:
        raise ValueError("frozen fold coverage mismatch")
    manifest = load_json(folder / "manifest.json")
    if manifest["signature"] != SIGNATURE or digest(manifest["protocol"]) != SIGNATURE:
        raise ValueError("frozen protocol signature mismatch")
    for dataset in DATASETS:
        check(source_path(SOURCE, dataset), manifest["protocol"]["source_sha256"][dataset])
    for name, sha in EXTRA_INPUTS.items():
        check(ROOT / name, sha)
    return {key: manifest[key] for key in ("signature", "protocol")}


def package_inputs():
    """One-time local export. No predictions, absolute paths or legacy reports."""
    manifest = verify(ORIGINAL, original=True)
    if ARCHIVE.exists():
        verify(ARCHIVE)
        return
    (ARCHIVE / "raw_data").mkdir(parents=True)
    write_json(ARCHIVE / "manifest.json", manifest)
    shutil.copyfile(ORIGINAL / "SHA256SUMS.txt", ARCHIVE / "original_checksums.txt")
    for path in sorted((ORIGINAL / "raw_data").glob("*.json")):
        shutil.copyfile(path, ARCHIVE / "raw_data" / path.name)
    verify(ARCHIVE)


if __name__ == "__main__":
    package_inputs()


def audit_main():
    """Audit masks, additive costs and exact references, not a new enumeration."""
    import numpy as np
    from metrics import nondominated_front
    from revision_v2_common import load_source

    searches = exact = verified = 0
    for dataset in DATASETS:
        for row in load_source(SOURCE, dataset):
            is_exact = row["algorithm"] == "exact_pareto"
            front = np.asarray(row["raw_front"], dtype=float)
            masks = np.asarray(row["pareto_masks" if is_exact else "raw_masks"])
            ctx = row["objective_context"]
            if (row["n_objectives"] != 3 or front.shape != (len(masks), 3) or not len(front)
                    or masks.shape[1:] != (12,) or not np.isin(masks, [0, 1]).all()
                    or not np.isfinite(front).all() or np.any(masks.sum(axis=1) == 0)
                    or not np.allclose(front[:, 1], masks @ ctx["combined_costs"] / ctx["cost_scale"],
                                       rtol=0, atol=1e-12)):
                raise ValueError(f"main mask, dimension or cost mismatch: {dataset}")
            if is_exact:
                if row["evaluated_subsets"] != 4095 or len(nondominated_front(front)) != len(front):
                    raise ValueError(f"invalid exact reference: {dataset}")
                exact += 1
            else:
                best = np.asarray(row["best_mask"])
                same_mask = np.all(masks == best, axis=1)
                same_value = np.all(np.isclose(front, row["best_validation_objectives"], rtol=0, atol=1e-12), axis=1)
                if (not np.any(same_mask & same_value) or best.sum() != row["selected_count"]
                        or not 0 <= row["test_error"] <= 1 or row["evaluation_count"] != 2000):
                    raise ValueError(f"main representative or budget mismatch: {dataset}")
                searches += 1
        for fold in range(5):
            info = load_json(ARCHIVE / "raw_data" / f"simple_{dataset}_fold_{fold}.json")["verification"]
            if not (info["all_four_prediction_label_hashes_match"] and
                    info["historical_representative_test_results_match"]):
                raise ValueError("historical prediction verification failed")
            verified += 1
    if (searches, exact, verified) != (1400, 70, 70):
        raise ValueError("main archive incomplete")
    return {"searches": searches, "exact_fronts": exact, "verified_fold_files": verified}
