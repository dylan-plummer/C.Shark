#!/bin/bash
#SBATCH --job-name=cshark_l2_xspecies
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --partition=gpu
#SBATCH --constraint gpul40s|gpu2h100

if [[ -n ${SLURM_JOB_ID:-} && ${DRY_RUN:-0} != 1 ]]; then
    module load CUDA/11.6.0
    eval "$(/home/dmp131/miniconda3/bin/conda shell.bash hook)"
    conda activate cshark
fi

#
# Layer-2 RAD21 model (RAD21 from the 7 other tracks, no DNA) trained across species: do more data and mouse + human
# training improve accuracy and generalization over the human 4-cell model (l2_4cell_poisson_s2077)?
# Same recipe as that model (examples/foundation_layer2_poisson_ablation.sh, task 1): Poisson loss,
# --layer2-no-seq, --layer2-clean-target, batch 4, checkpoints on val_corr_1d_first_layer_rad21 (chr10).
#
#   task  name               trained on                                              held out (chr10, every epoch)
#   0     xs_4cell_mesc      GM12878 H1 K562 HepG2 + mESC                            IMR-90 HCT116
#   1     xs_4cell_mouse3    GM12878 H1 K562 HepG2 + 3 mouse RAD21 experiments       IMR-90 HCT116
#   2     xs_6cell_mouse3    GM12878 H1 K562 HepG2 IMR-90 HCT116 + 3 mouse            -- (all the data but MCF-7)
#   3     mouse3_only        3 mouse RAD21 experiments                                IMR-90 HCT116 (mouse -> human)
#
# Compare: 0 vs l2_4cell_poisson_s2077 = does adding mouse help or hurt human cells (IMR-90/HCT116/MCF-7) and mouse;
# 1 vs 0 = more mouse RAD21 labels on the same inputs; 2 = everything (only MCF-7 left as an unseen human cell);
# 3 vs the human 4-cell model = which species' training transfers better to the other.
#
# Mouse data (mm10, foundation recipe; CTCF/H3K4me3/H3K27ac on the count-matched anchors of 2026-12-09):
#   mESC                         RAD21 = Hsieh 2022 dCTCF line, UNTREATED (SRR14924276/7); same 7 input tracks for all 3
#   Hsieh-RAD21-AID_untreated    RAD21 ChIP of the untreated RAD21-AID line (Hsieh 2022)
#   Hsieh-WAPL-AID_untreated     RAD21 ChIP of the untreated WAPL-AID line (Hsieh 2022)
# The three share one set of input tracks: they act as three RAD21 replicates of one input, so tasks 1-3 weight mouse
# ~3x a single human cell. Left out on purpose:
#   the Shah *_untreated conditions   their rad21.bw is a symlink to mESC's (the same data again)
#   every treated condition           no rad21.bw, or a treated RAD21 with the UNTREATED inputs (no condition vector
#                                     here, so it would teach the wrong input -> RAD21 map)
#   the CTCF-depletion (auxin) data   never on disk under data/mm10: the depletion benchmark stays zero-shot
# Caveat for the depletion benchmark (v2 inputs): its control RAD21 target (SRR14924276) is the same
# experiment as mESC's training RAD21. The benchmark is scored on chr15, which no task trains on (chr10 val, chr15
# test in every assembly), so read it as "trained cell, unseen chromosome", no longer "unseen species".
#
# Epoch budget: an epoch is every training cell's windows, so EPOCHS/PATIENCE default to the 4-cell model's
# 150/40 x 4 / (number of training cells): about the same maximum number of optimizer steps (mouse cells have ~10%
# fewer windows than human ones). Set EPOCHS/PATIENCE to override.
#
# Usage
#   sbatch examples/rad21_cross_species.sh                        # all 4 (cluster: STAGE=1)
#   sbatch --array=0 examples/rad21_cross_species.sh              # one
#   bash examples/rad21_cross_species.sh 0                        # no SLURM
#   SMOKE=1 bash examples/rad21_cross_species.sh 0                # 3 batches, 1 epoch, no wandb: does it run?
#   DRY_RUN=1 bash examples/rad21_cross_species.sh 1              # print the command
#   SEEDS="2077 2078" sbatch --array=0,4 examples/rad21_cross_species.sh   # task 0, two seeds
# After training: bash examples/rad21_cross_species_eval.sh NAME=CKPT ... (human 7-cell + mouse depletion benchmarks)
#
# Environment: REPO, PYTHON, DATA_ROOT (holds hg38/<cell>, mm10/<cell>, <asm>/dna_sequence, <asm>/centrotelo.bed;
# default: the local copy in cshark_local), STAGE=1 (copy the cells used to node-local $TMPDIR, links dereferenced),
# SAVE_ROOT, EPOCHS, PATIENCE, BATCH, WORKERS, SEEDS, WANDB=0, EXTRA.
set -euo pipefail

# array index = task + 4 * seed index
NAMES=(xs_4cell_mesc xs_4cell_mouse3 xs_6cell_mouse3 mouse3_only)
read -r -a SEED_LIST <<< "${SEEDS:-${SEED:-2077}}"
IDX=${1:-${SLURM_ARRAY_TASK_ID:-0}}
TASK=$(( IDX % 4 ))
SEED=${SEED_LIST[$(( IDX / 4 ))]:?array index $IDX needs seed $(( IDX / 4 )) in SEEDS="${SEED_LIST[*]}"}
NAME=${NAMES[$TASK]}

HUMAN4=(GM12878 H1 K562 HepG2)
MOUSE3=(mESC Hsieh-RAD21-AID_untreated Hsieh-WAPL-AID_untreated)
case $TASK in
  0) HUMAN=("${HUMAN4[@]}");             MOUSE=(mESC);             HELD=(IMR-90 HCT116) ;;
  1) HUMAN=("${HUMAN4[@]}");             MOUSE=("${MOUSE3[@]}");   HELD=(IMR-90 HCT116) ;;
  2) HUMAN=("${HUMAN4[@]}" IMR-90 HCT116); MOUSE=("${MOUSE3[@]}"); HELD=() ;;
  3) HUMAN=();                           MOUSE=("${MOUSE3[@]}");   HELD=(IMR-90 HCT116) ;;
esac
TRAIN=("${HUMAN[@]}" "${MOUSE[@]}")
N=${#TRAIN[@]}

REPO=${REPO:-/home/dmp131/C.Shark}
PYTHON=${PYTHON:-python}
DATA_ROOT=${DATA_ROOT:-/home/dmp131/C.Shark/foundation_model_data/data}
SAVE_ROOT=${SAVE_ROOT:-/home/dmp131/C.Shark/checkpoints/foundation_layer2_cross_species}
EPOCHS=${EPOCHS:-$(( (150 * 4 + N / 2) / N ))}
PATIENCE=${PATIENCE:-$(( (40 * 4 + N / 2) / N ))}
BATCH=${BATCH:-4}
WORKERS=${WORKERS:-$(( ${SLURM_CPUS_PER_TASK:-10} - 2 ))}
TRACKS=(ctcf atac rad21 h3k27ac h3k4me3 h3k9me3 h3k36me3 h3k27me3)
RUN=l2_${NAME}_poisson_s${SEED}
[ "${SMOKE:-0}" = 1 ] && { RUN=smoke_$RUN; SAVE_ROOT=${SMOKE_ROOT:-/tmp/cshark_smoke_$USER}; EPOCHS=${SMOKE_EPOCHS:-1}; WANDB=0; }

# every cell must have all 8 tracks (layer 2 alone cannot fill a missing one)
for c in "${HUMAN[@]}" "${HELD[@]}"; do d=$DATA_ROOT/hg38/$c/genomic_features
    for t in "${TRACKS[@]}"; do [ -e "$d/$t.bw" ] || { echo "missing $d/$t.bw"; exit 1; }; done; done
for c in "${MOUSE[@]}"; do d=$DATA_ROOT/mm10/$c/genomic_features
    for t in "${TRACKS[@]}"; do [ -e "$d/$t.bw" ] || { echo "missing $d/$t.bw"; exit 1; }; done; done

if [ "${STAGE:-0}" = 1 ] && [ "${DRY_RUN:-0}" != 1 ]; then
    LOCAL=${TMPDIR:?STAGE=1 needs TMPDIR}/cshark_data
    for asm in hg38 mm10; do
        if [ $asm = hg38 ]; then cells=("${HUMAN[@]}" "${HELD[@]}"); else cells=("${MOUSE[@]}"); fi
        (( ${#cells[@]} )) || continue
        mkdir -p "$LOCAL/$asm"
        echo "[stage] $DATA_ROOT/$asm/{${cells[*]}} -> $LOCAL/$asm"
        rsync -a --copy-links "$DATA_ROOT/$asm/centrotelo.bed" "$DATA_ROOT/$asm/dna_sequence" "$LOCAL/$asm/"
        for c in "${cells[@]}"; do
            mkdir -p "$LOCAL/$asm/$c"
            rsync -a --copy-links "$DATA_ROOT/$asm/$c/genomic_features" "$LOCAL/$asm/$c/"
        done
    done
    DATA_ROOT=$LOCAL
fi
export NUMPY_MADVISE_HUGEPAGE=0
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}

ASM=()
for c in "${MOUSE[@]}"; do ASM+=("$c=mm10"); done
CMD=("$PYTHON" "$REPO/src/cshark/training/train_hierarchical_with_enformer.py"
     --layer2-only --layer2-no-seq --layer2-clean-target
     --target-loss poisson
     --checkpoint-metric val_corr_1d_first_layer_rad21
     --data-root "$DATA_ROOT" --assembly hg38
     --celltypes "${TRAIN[@]}"
     --input-features "${TRACKS[@]}"
     --target-feature-size 65536
     --seed "$SEED"
     --num-gpu 1 --batch-size "$BATCH" --num-workers "$WORKERS"
     --max-epochs "$EPOCHS" --patience "$PATIENCE"
     --save_path "$SAVE_ROOT/$RUN" --run-name "$RUN")
(( ${#ASM[@]} )) && CMD+=(--celltype-assemblies "${ASM[@]}")
(( ${#HELD[@]} )) && CMD+=(--heldout-celltypes "${HELD[@]}")
[ "${SMOKE:-0}" = 1 ] && CMD+=(--limit-batches 3)
[ "${WANDB:-1}" = 1 ] && CMD+=(--use-wandb)
# shellcheck disable=SC2206
[ -n "${EXTRA:-}" ] && CMD+=($EXTRA)

echo "[xspecies] task $TASK ($NAME, seed $SEED): train ${TRAIN[*]} (mm10: ${MOUSE[*]:-none}); held out: ${HELD[*]:-none}; epochs $EPOCHS, patience $PATIENCE -> $SAVE_ROOT/$RUN"
if [ "${DRY_RUN:-0}" = 1 ]; then
    printf '%q ' "${CMD[@]}"; echo
    exit 0
fi
mkdir -p "$SAVE_ROOT/$RUN"
cd "$REPO"
exec "${CMD[@]}"
