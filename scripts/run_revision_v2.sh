#!/usr/bin/env bash
# Run from any working directory. No rg or new shell utilities are required.
set -euo pipefail
REVISION_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REVISION_ROOT"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

# Optional environment overrides keep this script portable.
REVISION_PYTHON="${REVISION_PYTHON:-python}"
REVISION_DATA_HOME="${REVISION_DATA_HOME:-$REVISION_ROOT/data/cache}"
REVISION_SOURCE="${REVISION_SOURCE:-$REVISION_ROOT/data/general_14}"
REVISION_DATASETS="${REVISION_DATASETS:-iris,wine,breast_cancer,banknote,segment,dry_bean,magic,spambase,optdigits,vehicle,page_blocks,letter,semeion,yeast}"
REVISION_FOLDS="${REVISION_FOLDS:-0,1,2,3,4}"
REVISION_OUT="${REVISION_OUT:-$REVISION_ROOT/results/revision_v2}"

"$REVISION_PYTHON" -u code/run_revision_v2.py \
  --datasets "$REVISION_DATASETS" --folds "$REVISION_FOLDS" \
  --source "$REVISION_SOURCE" --data-home "$REVISION_DATA_HOME" --output "$REVISION_OUT"
"$REVISION_PYTHON" -u code/analyze_revision_v2.py \
  --source "$REVISION_SOURCE" --output "$REVISION_OUT"
