#!/bin/bash
set -euo pipefail
REMOTE=${REMOTE:-dmp131@hpctransfer1.case.edu}
DEST=/home/dmp131/C.Shark/foundation_model_data/data     # cluster DATA_ROOT: change to your existing one

# 1. data: the 7 human cells + the 3 mouse RAD21 cells, sequences, blacklists (32 GB total if nothing is there yet)
# cd /home/dmp131/cshark_local/foundation_model_data/data
# rsync -avR --progress --copy-unsafe-links \
#     hg38/centrotelo.bed hg38/dna_sequence \
#     hg38/{GM12878,H1,K562,HepG2,IMR-90,HCT116,MCF-7}/genomic_features \
#     mm10/centrotelo.bed mm10/dna_sequence mm10/mESC/genomic_features \
#     mm10/Hsieh-{RAD21,WAPL}-AID_untreated/genomic_features \
#     $REMOTE:$DEST/

# 2. code: the trainer with --celltype-assemblies, plus the two new scripts
cd "${REPO:-$(dirname "$0")/..}"
rsync -avR --progress \
    src/cshark/training/train_hierarchical_with_enformer.py \
    examples/rad21_cross_species.sh examples/rad21_cross_species_eval.sh \
    $REMOTE:/home/dmp131/C.Shark/
