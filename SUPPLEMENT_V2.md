# Reproduction guide: PDDR-DOLS 2.0.1

## Offline paper verification

With the pinned environment active, run `bash scripts/reproduce_paper_v2.sh`.
Expect P0_PASS (exact paired statistics), P1_PASS (diagnostics and timing),
and P2_PASS (archived file agreement). These are integrity checks, not tests
of a favorable scientific result. The default command does not generate new
experiments or replace existing files. Run `python -B -m pytest -q code`
for regression tests. Byte agreement was tested on the original environment;
platform-dependent floating-point rounding can change the last decimal.

The 70 files in `data/revision_v2/raw_data` are the archived deterministic
results. The portable manifest retains the generation protocol and signature.
`original_checksums.txt` is a historical receipt, not a file list for this
distribution. The **current** checksum list is `data/paper_v2/SHA256SUMS.txt`;
its paths are relative to the repository root. Keep LF line endings.

All derived files are in `data/paper_v2/`:

- `table2.csv` through `table9.csv` and `figure2.csv` through `figure4.csv`
  contain unrounded source values. Error is a fraction unless marked percent.
  Table 5 uses decimal MB and mean within-dataset percentage reductions.
  Tables 3 and 7 use method minus comparator. Positive gains in Figures 2
  and 3 favor the focal algorithm. Table 8 blanks are inapplicable recall.
- `paired_main.csv` and `paired_domain.csv` contain all paired comparisons,
  raw differences, unadjusted 95% paired bootstrap intervals, raw and Holm
  p-values and oriented effects. Absolute differences <= 1e-12 count as ties
  and are removed before ranking, not before computing means or intervals.
  The main and independently timed domain archives are not pooled.
- `dataset_*.csv`, `relative_costs.csv`, `anchors.json` and `audit.json`
  document aggregation, scales, seeds, counts and protocols. Figure 4 uses
  separate two- and three-objective references, not a shared ranking.
- `context_pairs.csv`, `injection_runs.csv`, `timing_folds.csv` and
  `timing_summary.csv` separate logged successful injections and the
  independent descriptive retest. Five timing repeats are averaged per fold.

## Scope

The supplement tests whether the validation-selected representative and the
search-front results remain useful when compared with simple deterministic
references. It does not assume that PDDR-DOLS must win. A single classifier may
be sufficient on an easy dataset.

| Supplement | Purpose | Definition | Evaluations per outer fold |
| --- | --- | --- | --- |
| Full ensemble | Establish the unpruned error/cost reference | All 12 pool classifiers, frozen hard-vote rule | 1 |
| Single best classifier | Check whether an ensemble is needed | Best singleton by validation error, then normalized cost, margin loss and pool index | 12 |
| Greedy forward selection | Add a simple subset-search comparator | At each size choose the best one-member extension; no replacement; continue to size 12; return nondominated retained path | 78 |
| Normalization sensitivity | Check dependence of frontier comparisons on scaling | Recompute existing and greedy fronts using shared per-fold anchors and fixed theoretical bounds | No new search runs |

This is not Caruana ensemble selection with replacement, and it is not claimed
as an original algorithm. The representative is selected by the same validation
objective order as the original general experiment. Test outcomes never enter
selection, tie-breaking, stopping or threshold fitting. Greedy has no tuned
stopping rule. Rejected greedy trials do not enter the returned Pareto front.

The 14 datasets, five outer folds, split seed, inner validation fraction,
12-model pool, voting, objective definitions and frozen PDDR-DOLS are retained.
The three deterministic methods run once per fold: **210 new records** in
**70 fold files**, not five duplicates of each deterministic run. Historical
search results contribute 1,400 runs and 70 exact fronts. Their five optimizer
replicates are averaged within fold; five folds are then averaged within each
dataset. Dataset is the unit of statistical inference (14 overall; 9 development
and 5 historical independent-confirmation datasets are also shown separately).
The confirmation datasets have now been observed, so no new prospective claim
is made about their independence from every subsequent analysis.

## Run

From the repository root in the existing Python 3.10 environment:

```bash
conda activate pddr-dols
python -m pip install -r requirements.txt
python -m pytest -q code/test_revision_v2.py
```

First run one Iris fold in a separate smoke directory:

```bash
REVISION_DATASETS=iris REVISION_FOLDS=0 \
REVISION_OUT=results/revision_v2_smoke \
bash scripts/run_revision_v2.sh
```

Expected final status: `SUPPLEMENT_V2_PARTIAL_SMOKE_COMPLETE`, one raw fold
file, three new deterministic records. Smoke results are not paper evidence.

Then run all 14 datasets and five folds. The default cache is `data/cache/`.
Set `REVISION_DATA_HOME` to reuse another local cache:

```bash
REVISION_OUT=results/revision_v2_fresh bash scripts/run_revision_v2.sh
```

Expected final status: `SUPPLEMENT_V2_COMPLETE`, 70 raw fold files and 210 new
deterministic records. This means complete protocol/files, not that the method
outperforms the baselines or passes a significance threshold.

Rerunning the same command validates and skips complete fold results. A missing
fold is run; corrupt/incompatible files cause an explicit error. No original
archives are overwritten. If code, source, runtime versions or selected design
change, choose a new output directory (e.g. `REVISION_OUT=results/revision_v2_r2`)
so iterations cannot be mixed. Do not bypass hash checks. A mismatch requires
checking dataset identity/order and the frozen environment before proceeding.
The environment/source/code manifest makes the intended iteration reviewable.

To recompute reports without retraining, with the same implementation/runtime:

```bash
python code/analyze_revision_v2.py --output results/revision_v2_fresh
```

## Outputs and interpretation

Fresh-run artifacts stay under the selected `REVISION_OUT` (Git-ignored under results):

| Artifact | Contents |
| --- | --- |
| `manifest.json` | Version, code/source hashes, protocol, software versions and original Git HEAD |
| `raw_data/simple_*_fold_*.json` | Three deterministic results per fold, masks/path, objectives, test outcomes and validation evidence |
| `predictions/*.npz` | Local hash-verified reconstruction cache, excluded from future release data |
| `instance_metrics.json` | Existing stochastic runs and new deterministic results, under each normalization |
| `fold_means.json` | Optimizer means within fold, with actual replicate counts |
| `dataset_means.csv` | Per-dataset comparisons suitable for later manuscript tables |
| `analysis.json`, `summary.txt` | Completeness, estimates, paired 95% bootstrap CIs, exact signed-rank tests and Holm correction |
| `SHA256SUMS.txt` | Integrity manifest for result/report artifacts, excluding prediction caches |

Full/single are downstream point references and receive no competitive HV or
IGD+ claims. Greedy and stochastic frontier metrics use the same fold-specific
exact front. The shared-front normalization pools all five optimizer seeds
within a fold before fitting one set of anchors. Sensitivity uses fixed bounds
`[0,1]` for error/cost and `[0,2]` for margin loss, with normalized HV reference
`(1.1,1.1,1.1)`. These supplementary numbers must not be mixed with the original
seed-specific normalization reports, which remain unchanged.

Confidence intervals resample paired datasets 20,000 times with a fixed seed.
Tests enumerate all signs of nonzero paired midranks, including absolute-rank
ties. Holm adjustment covers the comparators for one metric/cohort/scale.
Sensitivity and subgroup analyses are supporting checks, not extra independent
replications. Five nonzero dataset pairs cannot attain a two-sided exact
unadjusted p-value below 0.0625; lack of significance there does not mean no
effect. Report magnitude, consistency and uncertainty without changing the
success criterion after seeing results.

Natural budgets are reported honestly rather than padded to 2,000. Current
runtime timings are not directly comparable with historical warm/shared-cache
timings, so no speedup test is performed. Inference/storage values are sums of
the original per-classifier measurements. They support the same archived cost
definition and are not a new end-to-end latency replication. No new cost vectors
are substituted into the historical optimization context.

## Release boundary

Version `2.0.1` packages the complete revised analysis. The `v2.0.0` tag
points to an earlier snapshot without these files. The deterministic
records were generated with `2.0.0.dev0`. Their manifest retains the original software
version, code hashes and protocol signature. These document data generation,
not the version of the offline analysis. A fresh run uses a separate manifest.
