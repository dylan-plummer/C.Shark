#!/bin/bash
# Score cross-species layer-2 checkpoints (examples/rad21_cross_species.sh) against the human four-cell model.
#
#   bash examples/rad21_cross_species_eval.sh NAME=CKPT [NAME=CKPT ...]
#
# Per NAME, inference only:
#   1. human: benchmark_layer2.py on the 7 foundation cells, chr10 + chr15 -> benchmarks/layer2_foundation/<NAME>,
#      then compare_layer2_benchmarks against the human 4-cell model (poisson_s2077, already benchmarked,
#      first = reference) -> benchmarks/layer2_foundation/compare_cross_species
#   2. mouse, zero-shot CTCF depletion: evaluate_rad21_ctcf_ko.py on the matched-anchor CTCF-AID inputs (WT_v2/KO_v2)
#      against the matched recipe RAD21 pair, as in the v2_human4cell reference run
#      -> benchmarks/rad21_ctcf_ko/v2_<NAME>
# (mESC-trained checkpoints have seen the control RAD21 experiment on chromosomes other than chr15: see the caveat in
# rad21_cross_species.sh.)  Existing outputs are skipped.  Environment: PYTHON, SKIP_HUMAN=1, SKIP_MOUSE=1.
set -euo pipefail
REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}
PYTHON=${PYTHON:-/home/dmp131/anaconda3/envs/cshark/bin/python}
I=${CTCF_AID_INPUTS:-/home/dmp131/cshark_local/ctcf_aid_inputs/mm10}
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH} NUMPY_MADVISE_HUGEPAGE=0
[ $# -ge 1 ] || { sed -n '2,14p' "$0"; exit 1; }
cd "$REPO"

REF=poisson_s2077=/mnt/jinstore/JinLab04/dmp131/C.Shark/checkpoints/layer2_foundation_4_cell_lines_RAD21_poisson.ckpt
[ "${SKIP_HUMAN:-0}" = 1 ] || GROUP_BY= COMPARE_NAME=compare_cross_species bash examples/benchmark_layer2_runs.sh "$REF" "$@"

[ "${SKIP_MOUSE:-0}" = 1 ] && exit 0
for arg in "$@"; do
    name=${arg%%=*} ckpt=${arg#*=}
    out=benchmarks/rad21_ctcf_ko/v2_$name
    [ -s "$out/metrics.json" ] && { echo "[xspecies-eval] $name: mouse done"; continue; }
    mkdir -p "$out"; echo "$ckpt" > "$out/checkpoint.txt"
    echo "[xspecies-eval] $name: CTCF depletion (mm10, zero-shot) -> $out"
    "$PYTHON" src/cshark/inference/evaluate_rad21_ctcf_ko.py --checkpoint "$ckpt" --out-dir "$out" \
        --label "$name, mm10 matched anchors" --wt-dir "$I/WT" --ko-dir "$I/KO" --ko-rad21 rad21.bw \
        --input-dir "$I/WT_v2" --ko-ctcf-scaled "$I/KO_v2/genomic_features/ctcf.bw" \
        --genes Cdiptos Pcdhga2 Notch1 Mesp1 2>&1 | grep --line-buffered -v 'Warning\|warn(\|it/s\]'
done
