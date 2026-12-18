#!/bin/bash
# Benchmark several layer-2 checkpoints the same way, then line them up.
#
#   bash examples/benchmark_layer2_runs.sh NAME=CKPT [NAME=CKPT ...]
#
#   bash examples/benchmark_layer2_runs.sh \
#       mse_s2077=checkpoints/l2_4cell_mse_log1p_s2077.ckpt \
#       poisson_s2077=checkpoints/l2_4cell_poisson_s2077.ckpt \
#       mse_s2078=checkpoints/l2_4cell_mse_log1p_s2078.ckpt \
#       poisson_s2078=checkpoints/l2_4cell_poisson_s2078.ckpt
#
# Each run -> $OUT/<NAME> (benchmark_layer2.py: metrics.tsv, figures, preds/);
# an existing <NAME>/metrics.tsv is skipped (delete it to redo).  Then
# compare_layer2_benchmarks.py -> $OUT/compare_<GROUP_BY or runs>; the first
# NAME is the reference (fig_delta is relative to it).
#
# Environment: DATA_ROOT (foundation data, local disk), OUT
# (benchmarks/layer2_foundation), GROUP_BY (target_loss; empty = no grouping),
# PYTHON, CHROMS ("chr10 chr15"), COMPARE_NAME.
set -euo pipefail
REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}
PYTHON=${PYTHON:-/home/dmp131/anaconda3/envs/cshark/bin/python}
DATA_ROOT=${DATA_ROOT:-/home/dmp131/cshark_local/foundation_model_data/data}
OUT=${OUT:-$REPO/benchmarks/layer2_foundation}
GROUP_BY=${GROUP_BY-target_loss}
CHROMS=${CHROMS:-chr10 chr15}
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH} NUMPY_MADVISE_HUGEPAGE=0
[ $# -ge 1 ] || { sed -n '2,20p' "$0"; exit 1; }

dirs=()
for spec in "$@"; do
    name=${spec%%=*}; ckpt=${spec#*=}
    [ "$name" != "$spec" ] || { echo "expected NAME=CKPT, got $spec"; exit 1; }
    dirs+=("$OUT/$name")
    if [ -s "$OUT/$name/metrics.tsv" ]; then
        echo "[runs] $name: already benchmarked"; continue
    fi
    echo "[runs] $name <- $ckpt"
    "$PYTHON" -m cshark.inference.benchmark_layer2 --checkpoint "$ckpt" --data-root "$DATA_ROOT" \
        --out "$OUT/$name" --label "$name" --chroms $CHROMS
done

cmp=${COMPARE_NAME:-compare_${GROUP_BY:-runs}}
"$PYTHON" -m cshark.inference.compare_layer2_benchmarks --runs "${dirs[@]}" --out "$OUT/$cmp" \
    ${GROUP_BY:+--group-by "$GROUP_BY"}
echo "[runs] -> $OUT/$cmp"
