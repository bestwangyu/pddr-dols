"""Recompute the paper archive offline, without training or writing to inputs."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from analyze_revision_v2 import compute_analysis
from paper_audit import audit_searches, audit_timing
from paper_domain import analyze_domain
from paper_inputs import ARCHIVE, EXTRA_INPUTS, SOURCE, audit_main, check, verify
from paper_statistics import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, ZERO_ATOL
from paper_tables import main_tables, paired_columns
from revision_v2_common import DATASETS, ROOT, file_digest, source_path, write_json

DEST = ROOT / "data/paper_v2"
EXPECTED = {
    "table2": 3, "table3": 6, "table4": 14, "table5": 4, "table6": 3,
    "table7": 3, "table8": 7, "table9": 5, "figure2": 56, "figure3": 126, "figure4": 28,
    "dataset_main": 196, "dataset_domain": 56, "paired_main": 264, "paired_domain": 9,
    "relative_costs": 8, "timing_folds": 20, "timing_summary": 4,
    "injection_runs": 700, "context_pairs": 70,
}


def build(folder: Path):
    manifest = verify(ARCHIVE)
    main_counts = audit_main()
    report, rows, folds = compute_analysis(ARCHIVE, SOURCE, manifest)
    outside = sum(row.get("points_outside_reference", 0) for row in rows)
    if (len(rows), len(folds), outside) != (3220, 980, 0):
        raise ValueError("incomplete normalization coverage or unexpected HV exclusion")
    domain = analyze_domain(ROOT)
    print("P0_PASS: exact paired statistics, 264 main + 9 domain comparisons")
    audit, timing = audit_searches(), audit_timing()
    print(f"P1_PASS: {audit['events']} injection events, {timing['n_records']} retest records")
    outputs = {
        **main_tables(report), "table6": audit["table6"],
        **{k: domain[k] for k in ("table7", "figure3", "figure4")},
        "dataset_domain": domain["dataset_means"],
        "paired_domain": [paired_columns(r) for r in domain["comparisons"]],
        "injection_runs": audit["runs"], "context_pairs": audit["contexts"],
        "timing_folds": timing["folds"], "timing_summary": timing["descriptive"],
    }
    counts = {key: len(values) for key, values in outputs.items()}
    if counts != EXPECTED:
        raise ValueError(f"unexpected output sizes: {counts}")
    for name, values in outputs.items():
        with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(values[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(values)
    write_json(folder / "anchors.json", report["normalizations"])
    write_json(folder / "audit.json", {
        "generation_signature": manifest["signature"], "main": {**report["counts"], **main_counts},
        "points_outside_reference": outside, "domain": domain["integrity"],
        "context_matches": audit["totals"], "successful_injection_events": audit["events"],
        "timing_records": timing["n_records"], "timing_inference": "descriptive fold means only",
        "bootstrap_samples": BOOTSTRAP_SAMPLES, "bootstrap_seed": BOOTSTRAP_SEED,
        "table6_seed": 20260824, "zero_atol": ZERO_ATOL, "dataset_order": DATASETS,
        "main_bootstrap_order": "lexical dataset order for paired tests; dataset_order for percentage reductions",
        "main_protocol": report["reporting_rules"], "domain_protocol": domain["protocol"], "csv_rows": counts,
    })
    inputs = [source_path(SOURCE, d) for d in DATASETS] + [ROOT / p for p in EXTRA_INPUTS]
    inputs += [ARCHIVE / "manifest.json", ARCHIVE / "original_checksums.txt"]
    inputs += list((ARCHIVE / "raw_data").glob("*.json"))
    inputs += [p for p in (ROOT / "code").glob("*.py") if not p.name.startswith("test_")]
    inputs += [ROOT / "requirements.txt", ROOT / "VERSION", ROOT / "scripts/reproduce_paper_v2.sh"]
    hashes = {p.relative_to(ROOT).as_posix(): file_digest(p) for p in inputs}
    hashes.update({(DEST / p.name).relative_to(ROOT).as_posix(): file_digest(p) for p in folder.iterdir()})
    (folder / "SHA256SUMS.txt").write_text(
        "".join(f"{sha}  {name}\n" for name, sha in sorted(hashes.items())), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true", help="create the paper snapshot once")
    args = parser.parse_args()
    if args.create and DEST.exists():
        raise FileExistsError("snapshot already exists; omit --create to verify")
    if not args.create:
        for line in (DEST / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
            sha, name = line.split("  ", 1)
            path = (ROOT / name).resolve()
            if not path.is_relative_to(ROOT):
                raise ValueError("checksum path outside repository")
            check(path, sha)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        build(folder)
        if args.create:
            import shutil
            shutil.copytree(folder, DEST)
        if {p.name for p in folder.iterdir()} != {p.name for p in DEST.iterdir() if not p.name.startswith(".")}:
            raise ValueError("unexpected paper snapshot file list")
        for path in folder.iterdir():
            check(DEST / path.name, file_digest(path))
    print("P2_PASS: Tables 2-9, Figures 2-4, audit and checksums verified")


if __name__ == "__main__":
    main()
