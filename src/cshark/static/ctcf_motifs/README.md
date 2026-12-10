# CTCF motif beds

One file per genome assembly. `cshark.inference.utils.motif_utils.write_ctcf_motif_bed`
picks the file by `--assembly`, and it draws the `[CTCF motif]` track under the CTCF bigwig
when `--ctcf-motif-p` is set. An assembly with no file here gets no motif track. The
function never falls back to another assembly's file.

| file | sequence scanned |
|---|---|
| `hg19.bed.gz` | `cshark_data/data/hg19/dna_sequence/chr*.fa.gz` |
| `hg38.bed.gz` | `cshark_data/data/hg38/dna_sequence/chr*.fa.gz` |
| `mm10.bed.gz` | `cshark_data/data/mm10/dna_sequence/chr*.fa.gz` |

Each file is scanned from the same per-chromosome sequence the model reads for that
assembly, primary chromosomes only (no chrM, random or alt contigs).

- **Motif:** JASPAR2024 **MA0139.2** (CTCF, 15 bp, consensus `GCCACCAGGGGGCGC`).
  `seq_ops._reverse_ctcf_motifs` uses the same matrix, so the arrows drawn are the motifs
  a `reverse_motif` run flips.
- **Scanner:** FIMO `--text --max-strand`, uniform background, p < 1e-4.
- **Columns** (tab-separated, no header):
  - `chrom`
  - `start` (0-based)
  - `end`
  - `strand` (`>` = +, `<` = −)
  - `score` = round(−log10 p × 100)

  So `--ctcf-motif-p 500` keeps motifs with p < 1e-5.
- **Orientation:** in MA0139.2's orientation, a convergent loop has `>` at its left anchor
  and `<` at its right.

Rebuild or add an assembly with:

```bash
python scripts/build_ctcf_motif_beds.py --assembly <name> --seq-dir <dir of chr*.fa.gz>
pytest tests/test_ctcf_motif_beds.py      # checks each file against its own genome
```

These files replace `static/ctcf_motifs_jaspar.bed`. That file came from MA0139.1 (19 bp),
was in hg19 coordinates, and was drawn on hg38 and mm10 figures alike.
