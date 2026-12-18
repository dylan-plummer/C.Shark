<img src="images/icon.png" alt="SCORE logo" width="128"/>

# C.Shark
Functional insulator (FIN) analysis through deep learning of 3D genome structure, epigenome, transcriptome, and DNA sequence. Based on [C.Origami](https://github.com/tanjimin/C.Origami).

## Installation

Clone the repo, install `uv`, then install dependencies:

```
git clone https://github.com/dylan-plummer/C.Shark.git
cd C.Shark
pip install uv
uv pip install .
```

If you plan on training your own model, instead run:

```
uv pip install .[training]
```

[Layer 2 RAD21 quickstart](examples/layer2_rad21.md) covers track normalization, SLURM training and held-out evaluation.
