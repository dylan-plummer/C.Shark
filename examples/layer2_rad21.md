# Layer 2 RAD21 quickstart

`--layer2-only` predicts RAD21 in **32 bp bins** from seven measured tracks. No Enformer or Hi-C is required. DNA input is off by default, but the loader still needs `dna_sequence/chr*.fa.gz` and `centrotelo.bed` under each assembly.

Run from the `layer2-rad21` repo root in the C.Shark environment. Set these paths in Bash, then [skip to training](#training) if tracks are ready.

```bash
export REPO="$PWD" PYTHON="$(command -v python)" PYTHONPATH="$PWD/src"
export DATA_ROOT="$PWD/foundation_model_data/data" SAVE_ROOT="$PWD/checkpoints/layer2"
```

## Preprocessing

[normalize_tracks.py](../src/cshark/preprocessing/normalize_tracks.py) pools replicates into counts per million (CPM) and compresses peaks above 10 while preserving their rank. **Fit anchors and calibration on training cells only.** Both exclude chr10 and chr15 by default.

For RAD21, supply each cell’s replicates together after `--bams`. Install `samtools` plus `bam2bw` or `figwig[bam2bw]`.

```bash
norm=cshark.preprocessing.normalize_tracks
cells=(GM12878 H1 K562 HepG2 IMR-90 HCT116)
for cell in "${cells[@]}"; do
  python -m "$norm" bam --assay chip --bams "raw/$cell/rad21.bam" --out "work/$cell/rad21.cpm.bw"
done
train=(work/{GM12878,H1,K562,HepG2}/rad21.cpm.bw)
python -m "$norm" anchors --bigwigs "${train[@]}" --out work/rad21.bed
python -m "$norm" calibrate --bigwigs "${train[@]}" --anchors work/rad21.bed --out work/rad21.json
for cell in "${cells[@]}"; do
  python -m "$norm" scale --calibration work/rad21.json --bigwig "work/$cell/rad21.cpm.bw" \
    --out "$DATA_ROOT/hg38/$cell/genomic_features/rad21.bw"
done
```

Repeat for all eight tracks. Reuse each calibration for held-out cells. Save **linear** bigWigs because the trainer applies `log1p`.

| Tracks (lowercase filenames) | Calibration |
| --- | --- |
| `rad21`, `ctcf`, `h3k4me3`, `h3k27ac`, `atac` | Shared peak anchors as above. Use `--assay atac` for ATAC. |
| `h3k9me3`, `h3k36me3`, `h3k27me3` | Skip anchors and use `calibrate --mode genome` without `--anchors`. |

For depletion, add `--wt-sidecar path/to/WT/rad21.bw.json` when scaling perturbed RAD21 to preserve global changes.

## Training

The trainer uses `rad21.bw` only as the target. It averages linear signal within bins and adds no noise to labels. Positions now follow genomic bins. Poisson is the default loss.

```bash
mkdir -p logs
DRY_RUN=1 bash examples/foundation_layer2_poisson_ablation.sh 1
sbatch --array=1 examples/foundation_layer2_poisson_ablation.sh
```

Task 1 trains on GM12878, H1, K562 and HepG2 with seed 2077. Omit `--array=1` to compare Poisson and log-MSE across two seeds. Set `WANDB=0` before `sbatch` to disable logging to W&B.

The job selects checkpoints in `$SAVE_ROOT/<run>/models/` by `val_corr_1d_first_layer_rad21` on training cells’ chr10. Report `heldout_<cell>_corr_rad21` for IMR-90 and HCT116. Reserve chr15 for [final benchmarking](benchmark_layer2_runs.sh).

For human-to-mouse transfer, [the six-cell job](rad21_human6_mesc_heldout.sh) uses `--heldout-celltypes mESC --celltype-assemblies mESC=mm10`.
