# Version history

## 2.0.0

PDDR-DOLS parameters, operators and the original paper-data archives are unchanged.

- Add full ensemble, validation-selected single best classifier, and greedy
  forward selection without replacement. All use the original voting and
  objective definitions. Greedy returns the nondominated retained forward
  path, not an all-evaluations archive.
- Reconstruct the frozen five-fold predictions, require exact prediction/label
  hashes, and reuse archived per-classifier costs. Refuse mixed contexts.
- Record natural budgets (1, 12 and 78 evaluations), selected path, test
  outcomes, prediction preparation time and provenance separately.
- Add fold checkpoints with checksum/source/code/protocol validation. Save all
  new outputs under ignored `results/revision_v2/`.
- Recompute both old search fronts and the new greedy front on a common
  per-fold scale, with fixed objective-bound sensitivity analysis. No old
  statistics are overwritten.
- Report optimizer/fold/dataset aggregation, separate development and historical
  confirmation cohorts, exact conditional signed-rank tests, Holm adjustment
  and paired dataset bootstrap confidence intervals.
- Add the missing statsmodels dependency needed by existing reproduction
  analysis scripts.

- Archive 210 deterministic results across 70 fold files and export the
  numerical sources for Tables 2-9 and Figures 2-4.
- Recompute paired tests for the separately timed domain experiment. Distinguish
  injected candidates from attempts and average technical repeats within folds.
- Verify 150 checksums and reproduce the archived results offline with
  `bash scripts/reproduce_paper_v2.sh`. Training and prediction caches are not needed.

## Existing archived results

The earlier code/data archive is available at
https://doi.org/10.5281/zenodo.23119297. The `data/general_14/`,
`data/domain_14/` and `data/resource_retest/` directories retain their original
experimental evidence; their data and historical protocols are not migrated
or relabeled by this release.
