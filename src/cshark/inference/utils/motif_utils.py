"""The CTCF motif track drawn under the CTCF bigwig, picked by genome assembly.

Motifs live in ``static/ctcf_motifs/<assembly>.bed.gz`` (hg19, hg38, mm10), one file per
assembly, built by ``scripts/build_ctcf_motif_beds.py`` from the same per-chromosome
sequence the model reads. Columns: chrom, start, end, strand ('>' / '<'), score, where
score = round(-log10(p) * 100), so ``--ctcf-motif-p 500`` keeps motifs with p < 1e-5.

There is deliberately no fallback: an assembly without a file gets no motif track, never
another assembly's motifs drawn at the wrong positions. (The single bundled bed this
replaces was hg19 and was drawn on hg38 and mm10 figures alike.)
"""
import os
from importlib.resources import files

import pandas as pd

MOTIF_COLUMNS = ['chrom', 'start', 'end', 'strand', 'q']
_ALIASES = {'grch37': 'hg19', 'grch38': 'hg38', 'grcm38': 'mm10'}


def ctcf_motif_file(assembly):
    """Path of the motif bed for ``assembly``, or None if there is none."""
    if not assembly:
        return None
    name = _ALIASES.get(assembly.lower(), assembly.lower())
    path = files('cshark').joinpath(f'static/ctcf_motifs/{name}.bed.gz')
    return str(path) if path.is_file() else None


def write_ctcf_motif_bed(assembly, min_score, chr_name=None, out_path='tmp/ctcf_motif.bed'):
    """Write the motifs scoring above ``min_score`` (on ``chr_name`` if given) to ``out_path``.

    Returns True if the file was written, False if this assembly has no motif file -- the
    caller should then leave the [CTCF motif] track out.
    """
    path = ctcf_motif_file(assembly)
    if path is None:
        print(f"[motif] No CTCF motif file for assembly '{assembly}'; CTCF motif track skipped.")
        return False
    motifs = pd.read_csv(path, sep='\t', names=MOTIF_COLUMNS)
    keep = motifs['q'] > min_score
    if chr_name is not None:
        keep &= motifs['chrom'] == chr_name
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    motifs.loc[keep].to_csv(out_path, sep='\t', header=False, index=False)
    return True
