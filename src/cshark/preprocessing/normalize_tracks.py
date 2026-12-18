"""Normalise 1D tracks so a value means the same thing in every experiment.

Three steps, each writing a bigWig plus a ``.json`` sidecar recording how it was made:

  1. bam      BAM(s) -- or tagAlign BED(.gz) of reads, e.g. 4DN/ENCODE ATAC --
              of one experiment (replicates pooled) -> signal in CPM.
              Reads are filtered (MAPQ >= 30; no duplicate / secondary /
              supplementary / QC-fail, unless --prefiltered), counted at their
              5' ends by bam2bw (``figwig bam2bw`` when available), shifted per
              assay, scaled to counts per million and summed over a window:

                chip   5' ends shifted half a fragment inward, summed over one
                       fragment (--fragment 200) = fragment coverage in CPM
                atac   Tn5 cut sites (+4 / -5), summed over --window 150
                dnase  cut sites, summed over --window 150

  2. anchors  (point tracks) Sites shared by most TRAINING experiments of one
              assay -> BED: summits within 200 bp in >= --min-frac of them.
              CTCF, RAD21, ATAC, H3K4me3, H3K27ac.  Broad marks (H3K9me3,
              H3K36me3, H3K27me3) have too few shared domains -- they use
              --mode genome below and need no anchors.

  3. calibrate  One per track, from the TRAINING cells only: put each sample in
              its own units (see below), take each sample's --quantile
              (99.95th) of 10 bp values, and set the track's multiplier so the
              median of those quantiles lands on --ceiling (10).  The JSON is
              then applied unchanged to every cell, train or held out.

                summit  unit = median of the sample's anchor values (max within
                        200 bp of each anchor)
                genome  offset = median of the sample's 1 kb bins, unit = their
                        99th percentile minus that median; values become
                        max(v - offset, 0) / unit.  Removes the background
                        pedestal that tracks ChIP efficiency, not biology.

  4. scale    v -> soft(max(v - offset, 0) * multiplier / unit), with the
              sample's own offset/unit and the track's calibration.  soft()
              is the identity up to --ceiling and log-compresses above it
              (ceiling + log1p(x - ceiling)): nothing is clipped flat, strong
              peaks keep their order, and the range stays ~0-10 (+ a short
              tail).  The sidecar's signal_to_background flags weak ChIPs.
              A perturbed sample (--wt-sidecar) instead takes its WT partner's
              factor times the ratio of their backgrounds, so a global change
              -- a CTCF knockout losing every peak -- survives.

No step looks at held-out chromosomes (--exclude-chroms, default chr10 chr15 =
GenomeDataset's val/test), and anchors/calibration use only training cells, so
held-out cells and chromosomes do not influence any training label.  Each
sample's own offset/unit uses that sample's own (training-chromosome) data, the
same kind of per-experiment statistic as CPM's total read count.

Why this scheme (foundation_model_data/normalization_test, 6 ENCODE cell lines,
2,740 constitutive RAD21 sites): CPM keeps which sites are strong far better
than ENCODE fold change over control (cross-cell-line site Spearman 0.57 vs
0.21); scaling each experiment to its anchors removes the ~1.6x antibody-
efficiency spread without clipping (held-out peak-level SD 0.70 -> 0.02 log2);
dividing by background does not (it widened the spread); and the per-chromosome
99.95th-percentile scaling of normalize_bigwig.py clipped 9-22% of RAD21 peaks.
Broad marks scaled on shared 5 kb domains kept a background pedestal of 0-3.5
(of 10) that followed antibody quality, and H1's focal H3K27me3 reached 744.

    python -m cshark.preprocessing.normalize_tracks bam --assay chip \\
        --bams rep1.bam rep2.bam --out work/K562/rad21.cpm.bw --prefiltered
    python -m cshark.preprocessing.normalize_tracks anchors \\
        --bigwigs work/{GM12878,H1,K562,HepG2}/rad21.cpm.bw --out anchors/hg38/rad21.bed
    python -m cshark.preprocessing.normalize_tracks calibrate --anchors anchors/hg38/rad21.bed \\
        --bigwigs work/{GM12878,H1,K562,HepG2}/rad21.cpm.bw --out calibration/hg38/rad21.json
    python -m cshark.preprocessing.normalize_tracks scale --calibration calibration/hg38/rad21.json \\
        --bigwig work/IMR-90/rad21.cpm.bw --out data/hg38/IMR-90/genomic_features/rad21.bw
    # broad marks: calibrate --mode genome (no --anchors), then scale as above
"""
import os
import re
import json
import shutil
import argparse
import subprocess
import tempfile

import numpy as np
import pyBigWig
from scipy.signal import find_peaks

from cshark.data.data_feature import bigwig_values

CANONICAL = re.compile(r'^chr([0-9]+|X|Y)$')
AUTOSOMES = re.compile(r'^chr[0-9]+$')
ASSAYS = {
    # assay: (+ strand shift, - strand shift, summing window); None = from --fragment
    'chip': (None, None, None),
    'atac': (4, -5, 150),
    'dnase': (0, 0, 150),
}
CHUNK = 20_000_000
HELD_OUT = ('chr10', 'chr15')     # GenomeDataset val / test chromosomes


def _tool():
    """``figwig bam2bw`` (bam2bw's faster successor, same arguments) if it and its
    extras are installed, else bam2bw."""
    import importlib.util
    for exe in ('figwig', 'bam2bw'):
        path = shutil.which(exe) or os.path.join(os.path.dirname(os.sys.executable), exe)
        if not os.path.exists(path):
            continue
        if exe == 'figwig':
            if all(importlib.util.find_spec(m) for m in ('isal', 'deflate')):
                return [path, 'bam2bw']
            continue                  # needs pip install 'figwig[bam2bw]'
        return [path]
    raise SystemExit('Neither figwig[bam2bw] nor bam2bw is installed (pip install bam2bw).')


def chrom_sizes_from_bam(bam, path):
    out = subprocess.run(['samtools', 'view', '-H', bam], check=True, capture_output=True, text=True).stdout
    sizes = [(m.group(1), int(m.group(2))) for m in re.finditer(r'@SQ\tSN:(\S+)\tLN:(\d+)', out)]
    sizes = [(c, n) for c, n in sizes if CANONICAL.match(c)]
    with open(path, 'w') as fh:
        fh.writelines(f'{c}\t{n}\n' for c, n in sizes)
    return dict(sizes)


def read_sizes(path):
    with open(path) as fh:
        return {c: int(n) for c, n, *_ in (line.split() for line in fh) if CANONICAL.match(c)}


def transform_bigwig(src, dst, fn, step, chroms=None, pad=0):
    """Write ``fn(values, chrom, start)`` of ``src`` to ``dst`` as ``step``-bp
    fixed-step bins.  ``fn`` gets the base-pair values of [start - pad, end + pad)
    and returns the base-pair values of [start, end)."""
    with pyBigWig.open(src) as bw:
        sizes = {c: n for c, n in bw.chroms().items() if (chroms is None or c in chroms)}
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        out = pyBigWig.open(dst, 'w')
        if out is None:                     # pyBigWig only prints a warning
            raise OSError(f'cannot open {dst} for writing')
        out.addHeader(list(sizes.items()))
        chunk = max(step, CHUNK // step * step)      # whole bins, so only a chromosome's end is partial
        for c, n in sizes.items():
            for s in range(0, n, chunk):
                e = min(s + chunk, n)
                lo, hi = max(0, s - pad), min(n, e + pad)
                v = np.nan_to_num(bigwig_values(bw, c, lo, hi), nan=0.0).astype(np.float64)
                if pad:     # zero-fill past the chromosome ends so v spans [s - pad, e + pad)
                    v = np.concatenate([np.zeros(lo - (s - pad)), v, np.zeros(e + pad - hi)])
                y = fn(v, c, s)[: e - s]
                nb = (e - s) // step
                if nb:
                    binned = y[: nb * step].reshape(nb, step).mean(1)
                    out.addEntries(c, s, values=binned.astype(np.float64), span=step, step=step)
                if (e - s) % step:            # the last, partial bin
                    out.addEntries(c, s + nb * step, values=np.array([y[nb * step:].mean()]),
                                   span=e - s - nb * step, step=step)
        out.close()


TAGALIGN = re.compile(r'\.(bed|tagAlign)(\.gz)?$')


def count_tagalign(paths, sizes, ps, ns, out_bw):
    """tagAlign reads (chrom, start, end, name, score, strand) -> per-base CPM of
    shifted 5' ends, written as a bigWig of the non-zero bases.  Same counting as
    bam2bw -u -r -sf 1e6: + strand at start + ps, - strand at end - 1 + ns."""
    import pandas as pd
    pos = {c: [] for c in sizes}
    for path in paths:
        for ch in pd.read_csv(path, sep='\t', header=None, usecols=[0, 1, 2, 5], names=['c', 's', 'e', 'strand'],
                              dtype={'c': str, 's': np.int64, 'e': np.int64, 'strand': str}, chunksize=5_000_000):
            ch = ch[ch.c.isin(sizes)]
            p = np.where(ch.strand.values == '+', ch.s.values + ps, ch.e.values - 1 + ns)
            for c, idx in ch.groupby('c').indices.items():
                q = p[idx]
                pos[c].append(q[(q >= 0) & (q < sizes[c])])
    total = sum(len(a) for v in pos.values() for a in v)
    out = pyBigWig.open(out_bw, 'w')
    out.addHeader(list(sizes.items()))
    for c, n in sizes.items():
        if not pos[c]:
            continue
        counts = np.bincount(np.concatenate(pos[c]), minlength=n)
        nz = np.flatnonzero(counts)
        if nz.size:
            out.addEntries([c] * nz.size, nz.tolist(), ends=(nz + 1).tolist(),
                           values=(counts[nz] * 1e6 / total).astype(float).tolist())
    out.close()
    return total


def box_sum(width):
    """Centred running sum over ``width`` bp; expects ``width`` bp of padding."""
    left = width // 2

    def fn(v, chrom, start):
        c = np.concatenate([[0.0], np.cumsum(v)])
        i = np.arange(width, len(v) - width + 1)          # positions of [start, end) in v
        return c[i - left + width] - c[i - left]
    return fn


def cmd_bam(args):
    ps, ns, window = ASSAYS[args.assay]
    if args.assay == 'chip':
        ps, ns, window = args.fragment // 2, -(args.fragment // 2), args.fragment
    window = args.window or window
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = tempfile.mkdtemp(dir=args.tmp or os.path.dirname(os.path.abspath(args.out)))
    try:
        sizes_path = args.sizes or os.path.join(tmp, 'chrom.sizes')
        tagalign = all(TAGALIGN.search(b) for b in args.bams)
        if tagalign and not args.sizes:
            raise SystemExit('tagAlign input needs --sizes (no BAM header to read chromosome sizes from).')
        if not args.sizes:
            chrom_sizes_from_bam(args.bams[0], sizes_path)
        bams = args.bams
        if tagalign:
            counts = os.path.join(tmp, 'counts.bw')
            n = count_tagalign(args.bams, read_sizes(sizes_path), ps, ns, counts)
            print(f'[normalize] {n:,} tagAlign reads counted', flush=True)
            transform_bigwig(counts, args.out, box_sum(window), args.step, pad=window)
        elif not args.prefiltered:
            bams = []
            for i, b in enumerate(args.bams):
                f = os.path.join(tmp, f'filtered{i}.bam')
                subprocess.run(['samtools', 'view', '-b', '-@', str(args.threads), '-F', '3852', '-q', str(args.mapq),
                                '-o', f, b], check=True)
                bams.append(f)
        if not tagalign:
            run_bam2bw(bams, sizes_path, os.path.join(tmp, 'counts'), ps, ns, args.threads)
            counts = [os.path.join(tmp, f) for f in os.listdir(tmp) if f.startswith('counts') and f.endswith('.bw')]
            if len(counts) != 1:
                raise RuntimeError(f'expected one unstranded bigWig from bam2bw, found {counts}')
            transform_bigwig(counts[0], args.out, box_sum(window), args.step, pad=window)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    meta = {'step': 'bam', 'assay': args.assay, 'inputs': [os.path.abspath(b) for b in args.bams],
            'input_format': 'tagAlign' if tagalign else 'bam',
            'prefiltered': args.prefiltered or tagalign, 'mapq': None if (args.prefiltered or tagalign) else args.mapq,
            'pos_shift': ps, 'neg_shift': ns, 'window_bp': window, 'bin_bp': args.step,
            'units': f'CPM of {"fragments" if args.assay == "chip" else "cut sites"} within {window} bp'}
    with open(args.out + '.json', 'w') as fh:
        json.dump(meta, fh, indent=2)
    print(f'[normalize] -> {args.out}')


def run_bam2bw(bams, sizes_path, name, ps, ns, threads):
    """Unstranded, shifted 5'-end counts scaled to CPM -> ``name``*.bw."""
    cmd = _tool() + bams + ['-s', sizes_path, '-n', name, '-u', '-r', '-sf', '1000000',
                            '-ps', str(ps), '-ns', str(ns)]
    if 'figwig' in cmd[0]:
        cmd += ['-p', str(threads)]
    print('[normalize] ' + ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)


# ---------------------------------------------------------------------------
# Anchors and scaling
# ---------------------------------------------------------------------------
BIN = 50          # bp, for summit calling and anchor read-out
HALF = 200        # bp, anchor neighbourhood
BROAD_BIN = 5000  # bp, broad-mark anchors
WARN_SNR = {'summit': 25.0, 'broad': 3.0, 'genome': 6.0}   # signal_to_background below this is flagged


def binned(bw, chrom, n_bins):
    v = np.nan_to_num(bigwig_values(bw, chrom, 0, n_bins * BIN), nan=0.0)
    return v.reshape(n_bins, BIN).mean(1)


def summits(v, fold):
    nz = v[v > 0]
    if not nz.size:
        return np.array([], dtype=int)
    return find_peaks(v, height=fold * np.median(nz), distance=1000 // BIN)[0]


def cmd_anchors(args):
    if args.mode == 'broad':
        return broad_anchors(args)
    bws = [pyBigWig.open(p) for p in args.bigwigs]
    chroms = sorted(set.intersection(*[set(b.chroms()) for b in bws]), key=lambda c: (len(c), c))
    chroms = [c for c in chroms if AUTOSOMES.match(c) and c not in args.exclude_chroms]
    w = HALF // BIN
    rows = []
    for c in chroms:
        nb = min(b.chroms(c) for b in bws) // BIN
        count = np.zeros(nb, np.int32)
        first = None
        for b in bws:
            s = summits(binned(b, c, nb), args.fold)
            m = np.zeros(nb + 1, np.int32)
            np.add.at(m, np.clip(s - w, 0, nb), 1)
            np.add.at(m, np.clip(s + w + 1, 0, nb), -1)
            count += np.cumsum(m[:-1]) > 0
            first = s if first is None else first
        need = int(np.ceil(args.min_frac * len(bws)))
        # one summit per shared site: the first sample's summits that are shared
        keep = first[count[first] >= need]
        rows += [(c, int(i) * BIN + BIN // 2, int(count[i])) for i in keep]
        print(f'[anchors] {c}: {len(keep)}', flush=True)
    for b in bws:
        b.close()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as fh:
        fh.writelines(f'{c}\t{p}\t{p + 1}\tanchor\t{n}\n' for c, p, n in rows)
    with open(args.out + '.json', 'w') as fh:
        json.dump({'mode': 'summit', 'bigwigs': [os.path.abspath(p) for p in args.bigwigs], 'min_frac': args.min_frac,
                   'excluded_chroms': list(args.exclude_chroms),
                   'summit_fold_over_median': args.fold, 'n_anchors': len(rows), 'chroms': chroms}, fh, indent=2)
    print(f'[anchors] {len(rows)} sites shared by >= {args.min_frac:.0%} of {len(args.bigwigs)} -> {args.out}')


def broad_anchors(args):
    """5 kb bins whose mean signal is >= --fold x the median bin in >= --min-frac of the experiments."""
    bws = [pyBigWig.open(p) for p in args.bigwigs]
    chroms = sorted(set.intersection(*[set(b.chroms()) for b in bws]), key=lambda c: (len(c), c))
    chroms = [c for c in chroms if AUTOSOMES.match(c) and c not in args.exclude_chroms]
    rows = []
    for c in chroms:
        nb = min(b.chroms(c) for b in bws) // BROAD_BIN
        count = np.zeros(nb, np.int32)
        for b in bws:
            v = np.array(b.stats(c, 0, nb * BROAD_BIN, type='mean', nBins=nb, exact=True), dtype=float)
            v = np.nan_to_num(v, nan=0.0)
            nz = v[v > 0]
            if nz.size:
                count += v >= args.fold * np.median(nz)
        need = int(np.ceil(args.min_frac * len(bws)))
        keep = np.flatnonzero(count >= need)
        rows += [(c, int(i) * BROAD_BIN, int(count[i])) for i in keep]
        print(f'[anchors] {c}: {len(keep)} broad bins', flush=True)
    for b in bws:
        b.close()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as fh:
        fh.writelines(f'{c}\t{s}\t{s + BROAD_BIN}\tanchor\t{n}\n' for c, s, n in rows)
    with open(args.out + '.json', 'w') as fh:
        json.dump({'mode': 'broad', 'bin_bp': BROAD_BIN, 'bigwigs': [os.path.abspath(p) for p in args.bigwigs],
                   'min_frac': args.min_frac, 'bin_fold_over_median': args.fold, 'n_anchors': len(rows),
                   'chroms': chroms}, fh, indent=2)
    print(f'[anchors] {len(rows)} broad bins enriched in >= {args.min_frac:.0%} of {len(args.bigwigs)} -> {args.out}')


def anchor_mode(path):
    """'summit' or 'broad', from the anchors' sidecar (BEDs without one are summit anchors)."""
    try:
        with open(path + '.json') as fh:
            return json.load(fh).get('mode', 'summit')
    except FileNotFoundError:
        return 'summit'


def read_anchors(path):
    out = {}
    with open(path) as fh:
        for line in fh:
            c, s, *_ = line.split('\t')
            out.setdefault(c, []).append(int(s))
    return {c: np.array(v) for c, v in out.items()}


def anchor_value(bw, chrom, pos, size, mode):
    """Max within +/- HALF bp of a summit anchor; mean over a broad anchor bin."""
    if mode == 'broad':
        m = bw.stats(chrom, pos, min(size, pos + BROAD_BIN), type='mean', exact=True)[0]
    else:
        m = bw.stats(chrom, max(0, pos - HALF), min(size, pos + HALF), type='max', exact=True)[0]
    return m or 0.0


def anchor_level(bw, anchors, mode='summit', exclude=HELD_OUT):
    """Median anchor value over all anchors (see anchor_value)."""
    vals = []
    sizes = bw.chroms()
    for c, pos in anchors.items():
        if c in sizes and c not in exclude:
            vals += [anchor_value(bw, c, int(p), sizes[c], mode) for p in pos]
    return float(np.median(vals)), len(vals)


def background_level(bw, anchors, n=5000, seed=0, exclude=HELD_OUT):
    """Median mean signal of ``n`` random autosomal 1 kb windows >= 10 kb from any anchor."""
    rng = np.random.default_rng(seed)
    sizes = {c: s for c, s in bw.chroms().items() if AUTOSOMES.match(c) and c not in exclude}
    names = sorted(sizes)
    w = np.array([sizes[c] for c in names], float)
    vals = []
    while len(vals) < n:
        c = names[rng.choice(len(names), p=w / w.sum())]
        s = int(rng.integers(0, sizes[c] - 1000))
        a = anchors.get(c)
        if a is not None and len(a) and np.abs(a - s).min() < 10_000:
            continue
        m = bw.stats(c, s, s + 1000, type='mean', exact=True)[0]
        if m is not None:
            vals.append(m)
    return float(np.median(vals))


GENOME_BIN = 1000


def genome_bins(bw, exclude=HELD_OUT):
    """Means of all 1 kb bins of the training autosomes."""
    out = []
    for c, n in bw.chroms().items():
        if AUTOSOMES.match(c) and c not in exclude and n >= GENOME_BIN:
            nb = n // GENOME_BIN
            out.append(np.array(bw.stats(c, 0, nb * GENOME_BIN, type='mean', nBins=nb, exact=True), dtype=float))
    return np.nan_to_num(np.concatenate(out), nan=0.0)


def sample_units(bw, mode, anchors=None, exclude=HELD_OUT):
    """(offset, unit, stats) putting one experiment in its own units: (v - offset) / unit."""
    if mode == 'genome':
        g = genome_bins(bw, exclude)
        med, p99 = float(np.median(g)), float(np.percentile(g, 99))
        return med, p99 - med, {'background_median': med, 'p99_1kb': p99,
                                'signal_to_background': p99 / med if med > 0 else float('inf')}
    level, n = anchor_level(bw, anchors, mode, exclude)
    bg = background_level(bw, anchors, exclude=exclude)
    return 0.0, level, {'anchor_median': level, 'n_anchors_read': n, 'background_median': bg,
                        'signal_to_background': level / bg if bg > 0 else float('inf')}


def sample_values(bw, n_windows=300, window=1_000_000, step=10, seed=0, exclude=HELD_OUT):
    """Values at ``step``-bp spacing from random 1 Mb windows of the training autosomes."""
    rng = np.random.default_rng(seed)
    sizes = {c: n for c, n in bw.chroms().items() if AUTOSOMES.match(c) and c not in exclude and n > window}
    names = sorted(sizes)
    w = np.array([sizes[c] for c in names], float)
    out = []
    for _ in range(n_windows):
        c = names[rng.choice(len(names), p=w / w.sum())]
        s = int(rng.integers(0, sizes[c] - window))
        out.append(np.nan_to_num(bigwig_values(bw, c, s, s + window), nan=0.0)[::step])
    return np.concatenate(out)


def soft_ceiling(x, ceiling):
    """Identity up to ``ceiling``, ceiling + log1p(x - ceiling) above (slope 1 at the join)."""
    over = x > ceiling
    if over.any():
        x = x.copy()
        x[over] = ceiling + np.log1p(x[over] - ceiling)
    return x


def calibration_mode(args):
    return 'genome' if args.mode == 'genome' else anchor_mode(args.anchors)


def cmd_calibrate(args):
    mode = calibration_mode(args)
    anchors = read_anchors(args.anchors) if mode != 'genome' else None
    per = []
    for path in args.bigwigs:
        with pyBigWig.open(path) as bw:
            off, unit, st = sample_units(bw, mode, anchors, args.exclude_chroms)
            v = np.maximum(sample_values(bw, exclude=args.exclude_chroms) - off, 0) / unit
        q = float(np.percentile(v, args.quantile))
        per.append({'bigwig': os.path.abspath(path), 'offset': off, 'unit': unit, 'quantile_in_units': q, **st})
        print(f'[calibrate] {path}: offset {off:.4f} unit {unit:.4f}  p{args.quantile:g} = {q:.2f} units  '
              f'signal/background {st["signal_to_background"]:.1f}', flush=True)
    qs = np.array([p['quantile_in_units'] for p in per])
    mult = args.ceiling / float(np.median(qs))
    meta = {'step': 'calibrate', 'mode': mode, 'anchors': os.path.abspath(args.anchors) if anchors else None,
            'quantile': args.quantile, 'ceiling': args.ceiling, 'multiplier': mult,
            'excluded_chroms': list(args.exclude_chroms), 'training_samples': per,
            'note': 'output = soft_ceiling(max(v - offset, 0) * multiplier / unit, ceiling)'}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(meta, fh, indent=2)
    print(f'[calibrate] {mode}: median p{args.quantile:g} {np.median(qs):.2f} units -> multiplier {mult:.3f}; '
          f'per-sample p{args.quantile:g} after scaling: ' + ', '.join(f'{q * mult:.1f}' for q in qs)
          + f' -> {args.out}')


def cmd_scale(args):
    if args.calibration:
        with open(args.calibration) as fh:
            cal = json.load(fh)
        mode, ceiling, mult = cal['mode'], cal['ceiling'], cal['multiplier']
        exclude = tuple(cal.get('excluded_chroms', HELD_OUT))
        anchors = read_anchors(cal['anchors']) if mode != 'genome' else None
        anchors_path = cal['anchors']
    else:                                     # legacy: anchor median -> --target, no ceiling
        mode, ceiling, mult, exclude = anchor_mode(args.anchors), None, args.target, tuple(args.exclude_chroms)
        anchors, anchors_path = read_anchors(args.anchors), args.anchors
    with pyBigWig.open(args.bigwig) as bw:
        offset, unit, st = sample_units(bw, mode, anchors, exclude)
    snr = st['signal_to_background']
    bg = st['background_median']
    meta = {'step': 'scale', 'source': os.path.abspath(args.bigwig), 'calibration': args.calibration and
            os.path.abspath(args.calibration), 'anchors': anchors_path and os.path.abspath(anchors_path),
            'mode': mode, **st, 'low_signal_to_background': bool(snr < WARN_SNR[mode]), 'ceiling': ceiling}
    if args.wt_sidecar:
        with open(args.wt_sidecar) as fh:
            wt = json.load(fh)
        # WT partner's scaling, then match backgrounds: peaks lost in the
        # perturbed sample stay lost instead of being scaled back up.
        factor = wt['factor'] * wt['background_median'] / bg
        if mode == 'genome':
            offset = wt['offset'] * bg / wt['background_median']
        meta.update(scaling='perturbed: WT factor x WT/perturbed background', wt_sidecar=os.path.abspath(args.wt_sidecar),
                    wt_factor=wt['factor'], wt_background_median=wt['background_median'])
    else:
        factor = mult / unit
        meta.update(scaling='calibrated' if args.calibration else 'anchor median -> target', unit=unit)
    meta.update(offset=offset, factor=factor)

    def fn(v, c, s):
        y = np.maximum(v - offset, 0) * factor if offset else v * factor
        return soft_ceiling(y, ceiling) if ceiling else y
    transform_bigwig(args.bigwig, args.out, fn, args.step)
    with open(args.out + '.json', 'w') as fh:
        json.dump(meta, fh, indent=2)
    print(f'[scale] {os.path.basename(args.bigwig)}: {mode} offset {offset:.4f} unit {unit:.4f} factor {factor:.3f}, '
          f'signal/background {snr:.1f} -> {args.out}')
    if snr < WARN_SNR[mode]:
        print(f'[scale] WARNING: signal/background {snr:.1f} < {WARN_SNR[mode]:.0f} -- weak experiment; '
              f'consider another one for this cell type.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('bam', help='BAM(s) -> CPM bigWig')
    b.add_argument('--bams', nargs='+', required=True, help='Replicates of one experiment; pooled.')
    b.add_argument('--assay', choices=list(ASSAYS), required=True)
    b.add_argument('--out', required=True)
    b.add_argument('--sizes', default=None, help='chrom.sizes; default: canonical chroms of the first BAM header.')
    b.add_argument('--fragment', type=int, default=200, help='chip: fragment length (shift = half of it).')
    b.add_argument('--window', type=int, default=None, help='Summing window; default per assay.')
    b.add_argument('--step', type=int, default=10, help='Output bin size (bp).')
    b.add_argument('--prefiltered', action='store_true', help='BAMs are already filtered (ENCODE "alignments").')
    b.add_argument('--mapq', type=int, default=30)
    b.add_argument('--threads', type=int, default=8)
    b.add_argument('--tmp', default=None)
    a = sub.add_parser('anchors', help='Shared sites of several experiments of one assay -> BED')
    a.add_argument('--bigwigs', nargs='+', required=True)
    a.add_argument('--out', required=True)
    a.add_argument('--min-frac', type=float, default=0.8)
    a.add_argument('--mode', choices=['summit', 'broad'], default='summit',
                   help='summit: point sites (CTCF, RAD21, ATAC, H3K4me3, H3K27ac); broad: 5 kb domains '
                        '(H3K9me3, H3K36me3, H3K27me3).')
    a.add_argument('--fold', type=float, default=None,
                   help='Summit height (summit) or bin mean (broad) over the median non-zero bin. '
                        'Default 10 (summit) / 3 (broad).')
    a.add_argument('--exclude-chroms', nargs='*', default=list(HELD_OUT))
    k = sub.add_parser('calibrate', help='Training cells of one track -> calibration JSON')
    k.add_argument('--bigwigs', nargs='+', required=True, help='CPM bigWigs of the TRAINING cells only.')
    k.add_argument('--anchors', default=None, help='Anchor BED (point tracks).')
    k.add_argument('--mode', choices=['anchors', 'genome'], default='anchors',
                   help='genome: broad marks (median-subtracted, 1 kb p99 units); anchors: point tracks.')
    k.add_argument('--quantile', type=float, default=99.95)
    k.add_argument('--ceiling', type=float, default=10.0)
    k.add_argument('--exclude-chroms', nargs='*', default=list(HELD_OUT))
    k.add_argument('--out', required=True)
    s = sub.add_parser('scale', help='CPM bigWig -> calibrated bigWig')
    s.add_argument('--bigwig', required=True)
    s.add_argument('--calibration', default=None, help='calibrate JSON (preferred).')
    s.add_argument('--anchors', default=None, help='Legacy: anchor median -> --target, no ceiling.')
    s.add_argument('--out', required=True)
    s.add_argument('--target', type=float, default=10.0)
    s.add_argument('--exclude-chroms', nargs='*', default=list(HELD_OUT))
    s.add_argument('--wt-sidecar', default=None, help='Scaled WT partner\'s .json: scale a perturbed sample to it.')
    s.add_argument('--step', type=int, default=10)
    args = p.parse_args()
    if args.cmd == 'anchors' and args.fold is None:
        args.fold = 10.0 if args.mode == 'summit' else 3.0
    if args.cmd == 'calibrate' and args.mode == 'anchors' and not args.anchors:
        p.error('calibrate --mode anchors needs --anchors')
    if args.cmd == 'scale' and not (args.calibration or args.anchors):
        p.error('scale needs --calibration (or legacy --anchors)')
    {'bam': cmd_bam, 'anchors': cmd_anchors, 'calibrate': cmd_calibrate, 'scale': cmd_scale}[args.cmd](args)


if __name__ == '__main__':
    main()
