#!/bin/bash
#SBATCH --job-name=cshark_l2_human6
#SBATCH --array=0-2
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
# Layer-2 RAD21 model (RAD21 from the 7 other tracks, no DNA) trained on all 6 human cell lines that carry the
# full 8-track input, with mESC held out as the cross-species evaluation cell. Three seeds, one per array task,
# so the spread between seeds can be read against the gap to the held-out cell.
#
#   array  seed   trained on (hg38)                                 held out (mm10, every epoch)
#   0      2077   GM12878 H1 K562 HepG2 IMR-90 HCT116               mESC
#   1      2078   "                                                 mESC
#   2      2079   "                                                 mESC
#
# Same recipe as the human four-cell model (l2_4cell_poisson_s2077, examples/foundation_layer2_poisson_ablation.sh
# task 1) and as examples/rad21_cross_species.sh: Poisson loss, --layer2-no-seq, --layer2-clean-target, batch 4,
# checkpoints on val_corr_1d_first_layer_rad21.
#
# MCF-7 is the one human cell left out: xs_6cell_mouse3 in rad21_cross_species.sh used the same 6, keeping MCF-7
# as an unseen human cell. Keeping that split means this run's human generalization can be read on MCF-7 with the
# existing eval script, and its cross-species generalization on mESC, without retraining anything.
#
# How "held out" works here, and what it does NOT do:
#   --heldout-celltypes mESC gives mESC its own validation dataloader on the val chromosome (chr10), logged every
#   epoch as heldout_mESC_corr_rad21 / _mse_log1p_rad21 / _loss_rad21. mESC is never trained on.
#   Checkpoint selection and early stopping stay on the TRAINING cells (val_corr_1d_first_layer_rad21): the
#   trainer refuses a heldout_* --checkpoint-metric on purpose. So mESC is a clean
#   probe -- nothing about it leaks into which epoch is kept. If you want mESC to drive early stopping, that needs
#   a trainer change, not a flag.
#   The chr15 test is not run here. Score it after training with examples/rad21_cross_species_eval.sh, which is
#   where the held-out-chromosome and depletion benchmarks live.
#
# mESC data (mm10, foundation recipe; CTCF/H3K4me3/H3K27ac on the count-matched anchors of 2026-12-09):
#   RAD21 = Hsieh 2022 dCTCF line, UNTREATED (SRR14924276/7).
# Caveat for the mm10 depletion benchmark (v2 inputs): its control RAD21 target is that same
# experiment. Here mESC is never trained on, so for these models the benchmark is genuinely unseen cell AND
# unseen species -- unlike the rad21_cross_species.sh tasks that train on mESC.
#
# Epoch budget: an epoch is every training cell's windows, so EPOCHS/PATIENCE default to the 4-cell model's
# 150/40 x 4 / 6 = 100/27, about the same maximum number of optimizer steps. Set EPOCHS/PATIENCE to override.
#
# Usage
#   sbatch examples/rad21_human6_mesc_heldout.sh                     # all 3 seeds (cluster: STAGE=1)
#   sbatch --array=0 examples/rad21_human6_mesc_heldout.sh           # one seed
#   bash examples/rad21_human6_mesc_heldout.sh 0                     # no SLURM
#   SMOKE=1 bash examples/rad21_human6_mesc_heldout.sh 0             # 3 batches, 1 epoch, no wandb: does it run?
#   DRY_RUN=1 bash examples/rad21_human6_mesc_heldout.sh 1           # print the command
#   SEEDS="11 22 33" sbatch examples/rad21_human6_mesc_heldout.sh    # different seeds
#
# Environment: REPO, PYTHON, DATA_ROOT (holds hg38/<cell>, mm10/<cell>, <asm>/dna_sequence, <asm>/centrotelo.bed;
# default: the local copy in cshark_local), STAGE=1 (copy the cells used to node-local $TMPDIR, links
# dereferenced), SAVE_ROOT, EPOCHS, PATIENCE, BATCH, WORKERS, SEEDS, WANDB=0, EXTRA.
set -euo pipefail

# array index = seed index
read -r -a SEED_LIST <<< "${SEEDS:-2077 2078 2079}"
IDX=${1:-${SLURM_ARRAY_TASK_ID:-0}}
SEED=${SEED_LIST[$IDX]:?array index $IDX has no seed in SEEDS="${SEED_LIST[*]}"}

HUMAN=(GM12878 H1 K562 HepG2 IMR-90 HCT116)
HELD=(mESC)
HELD_ASM=mm10
TRAIN=("${HUMAN[@]}")
N=${#TRAIN[@]}

REPO=${REPO:-/home/dmp131/C.Shark}
PYTHON=${PYTHON:-python}
DATA_ROOT=${DATA_ROOT:-/home/dmp131/C.Shark/foundation_model_data/data}
SAVE_ROOT=${SAVE_ROOT:-/home/dmp131/C.Shark/checkpoints/foundation_layer2_human6}
EPOCHS=${EPOCHS:-$(( (150 * 4 + N / 2) / N ))}
PATIENCE=${PATIENCE:-$(( (40 * 4 + N / 2) / N ))}
BATCH=${BATCH:-4}
WORKERS=${WORKERS:-$(( ${SLURM_CPUS_PER_TASK:-10} - 2 ))}
TRACKS=(ctcf atac rad21 h3k27ac h3k4me3 h3k9me3 h3k36me3 h3k27me3)
RUN=l2_human6_mesc_poisson_s${SEED}
[ "${SMOKE:-0}" = 1 ] && { RUN=smoke_$RUN; SAVE_ROOT=${SMOKE_ROOT:-/tmp/cshark_smoke_$USER}; EPOCHS=${SMOKE_EPOCHS:-1}; WANDB=0; }

# every cell must have all 8 tracks (layer 2 alone cannot fill a missing one)
for c in "${HUMAN[@]}"; do d=$DATA_ROOT/hg38/$c/genomic_features
    for t in "${TRACKS[@]}"; do [ -e "$d/$t.bw" ] || { echo "missing $d/$t.bw"; exit 1; }; done; done
for c in "${HELD[@]}"; do d=$DATA_ROOT/$HELD_ASM/$c/genomic_features
    for t in "${TRACKS[@]}"; do [ -e "$d/$t.bw" ] || { echo "missing $d/$t.bw"; exit 1; }; done; done

if [ "${STAGE:-0}" = 1 ] && [ "${DRY_RUN:-0}" != 1 ]; then
    LOCAL=${TMPDIR:?STAGE=1 needs TMPDIR}/cshark_data
    for asm in hg38 "$HELD_ASM"; do
        if [ "$asm" = hg38 ]; then cells=("${HUMAN[@]}"); else cells=("${HELD[@]}"); fi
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
for c in "${HELD[@]}"; do ASM+=("$c=$HELD_ASM"); done
CMD=("$PYTHON" "$REPO/src/cshark/training/train_hierarchical_with_enformer.py"
     --layer2-only --layer2-no-seq --layer2-clean-target
     --target-loss poisson
     --checkpoint-metric val_corr_1d_first_layer_rad21
     --data-root "$DATA_ROOT" --assembly hg38
     --celltypes "${TRAIN[@]}"
     --heldout-celltypes "${HELD[@]}"
     --celltype-assemblies "${ASM[@]}"
     --input-features "${TRACKS[@]}"
     --target-feature-size 65536
     --seed "$SEED"
     --num-gpu 1 --batch-size "$BATCH" --num-workers "$WORKERS"
     --max-epochs "$EPOCHS" --patience "$PATIENCE"
     --save_path "$SAVE_ROOT/$RUN" --run-name "$RUN")
[ "${SMOKE:-0}" = 1 ] && CMD+=(--limit-batches 3)
[ "${WANDB:-1}" = 1 ] && CMD+=(--use-wandb)
# shellcheck disable=SC2206
[ -n "${EXTRA:-}" ] && CMD+=($EXTRA)

echo "[human6] seed $SEED: train ${TRAIN[*]} (hg38); held out ${HELD[*]} ($HELD_ASM); epochs $EPOCHS, patience $PATIENCE -> $SAVE_ROOT/$RUN"
if [ "${DRY_RUN:-0}" = 1 ]; then
    printf '%q ' "${CMD[@]}"; echo
    exit 0
fi
mkdir -p "$SAVE_ROOT/$RUN"
cd "$REPO"
exec "${CMD[@]}"
