"""Build the genome-wide CTCF motif bed that C.Shark draws as its "CTCF motif" track.

One file per assembly, src/cshark/static/ctcf_motifs/<assembly>.bed.gz, scanned from the
same per-chromosome .fa.gz files the model reads (cshark_data/data/<assembly>/dna_sequence/),
so the motif positions are in exactly the coordinates of that assembly's predictions.

  motif      JASPAR2024 MA0139.2 (CTCF, 15 bp) -- the matrix seq_ops._reverse_ctcf_motifs
             also uses, so the drawn arrows are the motifs a reverse_motif run flips
  scanner    FIMO --text --max-strand, uniform background, p < --thresh (default 1e-4)
  columns    chrom, start (0-based), end, strand ('>' = +, '<' = -), score, no header,
             score = round(-log10(p) * 100) -- so --ctcf-motif-p 500 means p < 1e-5

    python scripts/build_ctcf_motif_beds.py --assembly hg38 \\
        --seq-dir .../cshark_data/data/hg38/dna_sequence [--threads 8]
"""
import argparse
import gzip
import math
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, 'src', 'cshark', 'static', 'ctcf_motifs')
PRIMARY = re.compile(r'^chr([0-9]+|X|Y)\.fa\.gz$')       # no chrM, no random/alt contigs


def write_meme(path):
    import numpy as np
    from pyjaspar import jaspardb
    m = jaspardb(release='JASPAR2024').fetch_motif_by_id('MA0139.2')
    rows = np.array([m.counts[b] for b in 'ACGT'], dtype=float).T
    rows /= rows.sum(1, keepdims=True)
    with open(path, 'w') as f:
        f.write('MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n'
                'Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n'
                f'MOTIF MA0139.2 CTCF\nletter-probability matrix: alength= 4 w= {len(rows)}\n')
        for r in rows:
            f.write(' '.join(f'{x:.6f}' for x in r) + '\n')


def scan_chrom(fa_gz, meme, fimo, thresh, tmp):
    """FIMO over one chromosome -> list of (chrom, start, end, strand, score)."""
    fa = os.path.join(tmp, os.path.basename(fa_gz)[:-3])
    with gzip.open(fa_gz, 'rb') as src, open(fa, 'wb') as dst:
        shutil.copyfileobj(src, dst)
    proc = subprocess.run([fimo, '--text', '--skip-matched-sequence', '--max-strand',
                           '--thresh', str(thresh), meme, fa],
                          capture_output=True, text=True, check=True)
    os.remove(fa)
    out = []
    for line in proc.stdout.splitlines()[1:]:
        p = line.split('\t')
        # motif_id alt_id sequence_name start stop strand score p-value q-value
        out.append((p[2], int(p[3]) - 1, int(p[4]), '>' if p[5] == '+' else '<',
                    int(round(-math.log10(float(p[7])) * 100))))
    print(f'  {os.path.basename(fa_gz)[:-6]:6s} {len(out):8,d} motifs', flush=True)
    return out


def chrom_key(name):
    c = name[3:]
    return (0, int(c)) if c.isdigit() else (1, c)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--assembly', required=True)
    ap.add_argument('--seq-dir', required=True, help='per-chromosome chr*.fa.gz directory')
    ap.add_argument('--thresh', type=float, default=1e-4)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--fimo', default=shutil.which('fimo') or '/home/xxl1432/miniforge3/bin/fimo')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(OUT_DIR, f'{a.assembly}.bed.gz')
    os.makedirs(os.path.dirname(out), exist_ok=True)

    fas = sorted((f for f in os.listdir(a.seq_dir) if PRIMARY.match(f)),
                 key=lambda f: chrom_key(f[:-6]))
    print(f'{a.assembly}: {len(fas)} chromosomes from {a.seq_dir}, p < {a.thresh:g}')
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmp:
        meme = os.path.join(tmp, 'MA0139.2.meme')
        write_meme(meme)
        with ThreadPoolExecutor(a.threads) as ex:
            res = list(ex.map(lambda f: scan_chrom(os.path.join(a.seq_dir, f), meme, a.fimo,
                                                   a.thresh, tmp), fas))
    rows = sorted((r for chunk in res for r in chunk), key=lambda r: (chrom_key(r[0]), r[1]))
    with gzip.open(out, 'wt') as f:
        for r in rows:
            f.write('\t'.join(map(str, r)) + '\n')
    print(f'wrote {len(rows):,} motifs to {out}')


if __name__ == '__main__':
    main()
