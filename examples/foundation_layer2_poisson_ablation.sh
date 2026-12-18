#!/bin/bash
#SBATCH --job-name=cshark_l2_poisson
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%A_%a.out
# #SBATCH --partition=gpu          # set for your cluster
#
# Layer-2 (RAD21 from the 7 other tracks, no DNA) loss ablation on the
# foundation-model data: --target-loss mse_log1p vs poisson, 2 seeds each.
#
#   task  loss       seed
#   0     mse_log1p  2077
#   1     poisson    2077
#   2     mse_log1p  2078
#   3     poisson    2078
#
# Split (no leakage; see normalize_tracks.py): train GM12878 H1 K562 HepG2 on
# all chromosomes but chr10/chr15; IMR-90 + HCT116 are never trained on and are
# scored on chr10 every epoch (heldout_<cell>_corr_rad21 / _mse_log1p_rad21);
# MCF-7 and chr15 stay untouched for the final test.
#
# Held fixed so only the loss differs:
#   --layer2-clean-target   no augmentation noise on the rad21 target (with it,
#                           Poisson sees upward-biased labels at background)
#   --checkpoint-metric     val_corr_1d_first_layer_rad21 (val_loss is in each
#                           loss's own units, so it can't pick checkpoints fairly)
# Compare runs on heldout_*_corr_rad21 and heldout_*_mse_log1p_rad21 (logged
# for both losses).
#
# Usage
#   sbatch examples/foundation_layer2_poisson_ablation.sh            # all 4
#   sbatch --array=1 examples/foundation_layer2_poisson_ablation.sh  # one
#   bash examples/foundation_layer2_poisson_ablation.sh 1            # no SLURM
#   DRY_RUN=1 bash examples/foundation_layer2_poisson_ablation.sh 1  # print command
#
# Environment (defaults are hiview10 paths):
#   REPO        C.Shark checkout                     (run with PYTHONPATH=$REPO/src)
#   PYTHON      python of the cshark env
#   DATA_ROOT   dir holding hg38/<cell>/genomic_features, hg38/dna_sequence,
#               hg38/centrotelo.bed (~27 GB: foundation_model_data/data)
#   SAVE_ROOT   checkpoints go to $SAVE_ROOT/<run name>
#   STAGE=1     copy DATA_ROOT to node-local $TMPDIR first.  Do this on NFS:
#               cold 2 Mb bigWig reads were 140x slower than local disk.
#   EPOCHS, PATIENCE, BATCH, WORKERS, WANDB=0 to disable wandb
set -euo pipefail

TASK=${1:-${SLURM_ARRAY_TASK_ID:-0}}
LOSSES=(mse_log1p poisson mse_log1p poisson)
SEEDS=(2077 2077 2078 2078)
LOSS=${LOSSES[$TASK]}
SEED=${SEEDS[$TASK]}

REPO=${REPO:-/home/dmp131/C.Shark}
PYTHON=${PYTHON:-/home/dmp131/anaconda3/envs/cshark/bin/python}
DATA_ROOT=${DATA_ROOT:-/home/dmp131/cshark_local/foundation_model_data/data}
SAVE_ROOT=${SAVE_ROOT:-/mnt/jinstore/JinLab04/dmp131/C.Shark/checkpoints/foundation_layer2_loss_ablation}
EPOCHS=${EPOCHS:-150}
PATIENCE=${PATIENCE:-40}
BATCH=${BATCH:-4}
WORKERS=${WORKERS:-$(( ${SLURM_CPUS_PER_TASK:-10} - 2 ))}
NAME=l2_4cell_${LOSS}_s${SEED}

if [ "${STAGE:-0}" = 1 ] && [ "${DRY_RUN:-0}" != 1 ]; then
    LOCAL=${TMPDIR:?STAGE=1 needs TMPDIR}/cshark_data
    mkdir -p "$LOCAL"
    echo "[stage] $DATA_ROOT -> $LOCAL"
    rsync -a --copy-links "$DATA_ROOT/" "$LOCAL/"
    DATA_ROOT=$LOCAL
fi

# NumPy's huge-page madvise stalls DataLoader workers on hosts with THP
# defrag=madvise (45.8 s vs 1.0 s per sample on hiview10). cshark.data turns it
# off at import; the env var also covers anything imported earlier.
export NUMPY_MADVISE_HUGEPAGE=0
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}

CMD=("$PYTHON" "$REPO/src/cshark/training/train_hierarchical_with_enformer.py"
     --layer2-only --layer2-no-seq --layer2-clean-target
     --target-loss "$LOSS"
     --checkpoint-metric val_corr_1d_first_layer_rad21
     --data-root "$DATA_ROOT" --assembly hg38
     --celltypes GM12878 H1 K562 HepG2
     --heldout-celltypes IMR-90 HCT116
     --input-features ctcf atac rad21 h3k27ac h3k4me3 h3k9me3 h3k36me3 h3k27me3
     --target-feature-size 65536
     --seed "$SEED"
     --num-gpu 1 --batch-size "$BATCH" --num-workers "$WORKERS"
     --max-epochs "$EPOCHS" --patience "$PATIENCE"
     --save_path "$SAVE_ROOT/$NAME" --run-name "$NAME")
[ "${WANDB:-1}" = 1 ] && CMD+=(--use-wandb)

echo "[ablation] task $TASK: loss=$LOSS seed=$SEED -> $SAVE_ROOT/$NAME"
if [ "${DRY_RUN:-0}" = 1 ]; then
    printf '%q ' "${CMD[@]}"; echo
    exit 0
fi
mkdir -p "$SAVE_ROOT/$NAME"
cd "$REPO"
exec "${CMD[@]}"
