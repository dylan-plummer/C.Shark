"""The bundled CTCF motif beds must match the genome they are named after.

The bed these replaced was hg19 yet was drawn on hg38 and mm10 plots, and nothing noticed:
a wrong-assembly motif file raises no error, it just puts arrows in the wrong places. So for
each assembly, take a sample of strong motifs, read the bases at those positions from that
assembly's own sequence files, and check they really are CTCF motifs on the stated strand.
A control runs the hg19 file against hg38 sequence and must fail the same check.

Needs the cshark sequence folders; set CSHARK_DATA to the folder holding hg19/, hg38/,
mm10/ (default: the lab copy). Skipped where a folder is missing.

    pytest tests/test_ctcf_motif_beds.py
"""
import gzip
import os

import numpy as np
import pandas as pd
import pytest

from cshark.inference.utils.motif_utils import MOTIF_COLUMNS, ctcf_motif_file, write_ctcf_motif_bed

DATA = os.environ.get('CSHARK_DATA',
                      '/mnt/jinstore/JinLab03/xxl1432/HiCorr_Deeploop/11.C.shark_checkpoints/'
                      'cshark_data/data')
CHROM = 'chr19'          # present in all three, and small
N_SAMPLE = 300
MIN_SCORE = 500          # p < 1e-5


def read_chrom(assembly, chrom):
    path = os.path.join(DATA, assembly, 'dna_sequence', f'{chrom}.fa.gz')
    if not os.path.exists(path):
        pytest.skip(f'no sequence for {assembly} at {path}')
    with gzip.open(path, 'rt') as f:
        return ''.join(line.strip() for line in f if not line.startswith('>')).upper()


def log_odds_matrix():
    from pyjaspar import jaspardb
    m = jaspardb(release='JASPAR2024').fetch_motif_by_id('MA0139.2')
    counts = np.array([m.counts[b] for b in 'ACGT'], dtype=float)     # 4 x w
    prob = (counts + 0.25) / (counts + 0.25).sum(0)
    return np.log2(prob / 0.25)


def scores(seq, starts, ends, pwm, reverse):
    """PWM log-odds of each [start, end) site, read forward or as its reverse complement."""
    idx = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    comp = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A'}
    out = []
    for s, e in zip(starts, ends):
        site = seq[s:e]
        if reverse:
            site = ''.join(comp.get(b, 'N') for b in reversed(site))
        out.append(sum(pwm[idx[b], i] if b in idx else -2.0 for i, b in enumerate(site)))
    return np.array(out)


def check(motif_assembly, seq_assembly):
    """(median score on the stated strand, fraction where the stated strand beats the other)."""
    path = ctcf_motif_file(motif_assembly)
    assert path is not None, f'no motif file for {motif_assembly}'
    m = pd.read_csv(path, sep='\t', names=MOTIF_COLUMNS)
    m = m[(m.chrom == CHROM) & (m.q > MIN_SCORE)]
    m = m.sample(min(N_SAMPLE, len(m)), random_state=0)
    seq = read_chrom(seq_assembly, CHROM)
    pwm = log_odds_matrix()
    fwd = m.strand.values == '>'
    stated = np.where(fwd, scores(seq, m.start, m.end, pwm, False),
                      scores(seq, m.start, m.end, pwm, True))
    other = np.where(fwd, scores(seq, m.start, m.end, pwm, True),
                     scores(seq, m.start, m.end, pwm, False))
    return float(np.median(stated)), float((stated > other).mean())


@pytest.mark.parametrize('assembly', ['hg19', 'hg38', 'mm10'])
def test_motifs_match_their_own_genome(assembly):
    median, strand_ok = check(assembly, assembly)
    assert median > 10, f'{assembly}: median log-odds {median:.1f}, sites are not CTCF motifs'
    assert strand_ok > 0.95, f'{assembly}: strand right for only {strand_ok:.0%}'


def test_wrong_assembly_is_caught():
    median, _ = check('hg19', 'hg38')
    assert median < 0, f'hg19 motifs on hg38 sequence scored {median:.1f}; the check has no power'


def test_unknown_assembly_gives_no_track(tmp_path):
    assert ctcf_motif_file('mm39') is None
    out = tmp_path / 'ctcf_motif.bed'
    assert write_ctcf_motif_bed('mm39', 500, 'chr1', str(out)) is False
    assert not out.exists()


def test_aliases_and_filter(tmp_path):
    assert ctcf_motif_file('GRCh38') == ctcf_motif_file('hg38')
    out = tmp_path / 'ctcf_motif.bed'
    assert write_ctcf_motif_bed('hg38', 500, 'chr21', str(out))
    m = pd.read_csv(out, sep='\t', names=MOTIF_COLUMNS)
    assert len(m) and (m.chrom == 'chr21').all() and (m.q > 500).all()
    assert set(m.strand) <= {'>', '<'}
