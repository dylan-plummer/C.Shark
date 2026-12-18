"""Compare normalisations of one assay across cell types: are the values comparable?

    python -m cshark.preprocessing.compare_normalizations --spec tracks.tsv \\
        --anchors anchors/hg38/rad21.bed --out figs/rad21 \\
        --loci chr8:127500000-128000000 chr7:27050000-27300000

``--spec`` is a TSV with columns ``cell  version  path`` (one bigWig per row; a
cell may lack some versions).  Versions are drawn in the order they first
appear.  Figures:

  fig_loci_<locus>     rows = cells, columns = versions, one y-axis per column
                       (the same signal should look the same in every row)
  fig_anchor_levels    per version, each cell's distribution of anchor-site
                       values (max within +/- 200 bp); background median marked
  fig_cross_cell       per version, anchor values of cell pairs, log-log, with
                       Spearman -- do strong sites stay strong?
  summary.tsv          per cell x version: anchor median, background median,
                       their ratio, fraction of anchor values at the version's
                       maximum (clipping)
"""
import os
import re
import argparse
import itertools

import numpy as np
import pandas as pd
import pyBigWig
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from cshark.data.data_feature import bigwig_values
from cshark.preprocessing.normalize_tracks import read_anchors, anchor_mode, anchor_value, AUTOSOMES

PALETTE = ['#3a4fbf', '#d1495b', '#2a9d8f', '#f5a623', '#7b2cbf', '#555555', '#8c564b', '#17becf']


def anchor_values(path, anchors, mode):
    with pyBigWig.open(path) as bw:
        sizes = bw.chroms()
        return np.array([anchor_value(bw, c, pos, sizes[c], mode) if c in sizes else np.nan for c, pos in anchors],
                        float)


def background(path, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    with pyBigWig.open(path) as bw:
        sizes = {c: s for c, s in bw.chroms().items() if AUTOSOMES.match(c)}
        names = sorted(sizes)
        w = np.array([sizes[c] for c in names], float)
        vals = []
        for _ in range(n):
            c = names[rng.choice(len(names), p=w / w.sum())]
            s = int(rng.integers(0, sizes[c] - 1000))
            m = bw.stats(c, s, s + 1000, type='mean', exact=True)[0]
            vals.append(m if m is not None else 0.0)
    return float(np.median(vals))


def parse_locus(s):
    c, rng = s.split(':')
    a, b = (int(x.replace(',', '')) for x in rng.split('-'))
    return c, a, b


def plot_locus(spec, cells, versions, locus, path, bins=1000):
    c, a, b = parse_locus(locus)
    fig, axes = plt.subplots(len(cells), len(versions), figsize=(3.6 * len(versions), 1.0 * len(cells) + 1.2),
                             squeeze=False, sharex=True)
    x = np.linspace(a, b, bins, endpoint=False) / 1e6
    for j, v in enumerate(versions):
        tracks = {}
        for cell in cells:
            row = spec[(spec.cell == cell) & (spec.version == v)]
            if len(row):
                with pyBigWig.open(row.path.iloc[0]) as bw:
                    vals = np.nan_to_num(bigwig_values(bw, c, a, b), nan=0.0)
                tracks[cell] = vals[: (b - a) // bins * bins].reshape(bins, -1).mean(1)
        top = max((t.max() for t in tracks.values()), default=1) or 1
        for i, cell in enumerate(cells):
            ax = axes[i, j]
            if cell in tracks:
                ax.fill_between(x, 0, tracks[cell], color=PALETTE[j % len(PALETTE)], lw=0, step='mid')
                ax.set_ylim(0, top * 1.05)
            else:
                ax.text(0.5, 0.5, 'n/a', transform=ax.transAxes, ha='center', va='center', color='#999999')
                ax.set_yticks([])
            ax.tick_params(labelsize=7)
            for s in ('top', 'right'):
                ax.spines[s].set_visible(False)
            if j == 0:
                ax.set_ylabel(cell, fontsize=8, rotation=0, ha='right', va='center')
            if i == 0:
                ax.set_title(v, fontsize=10)
        axes[-1, j].set_xlabel(f'{c} (Mb)', fontsize=8)
    fig.suptitle(f'{locus}  (y-axis shared within a column)', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path + '.png', dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--spec', required=True)
    p.add_argument('--anchors', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--loci', nargs='*', default=[])
    p.add_argument('--n-anchors', type=int, default=3000, help='Random subset of anchors read per track.')
    p.add_argument('--label', default='')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    spec = pd.read_csv(args.spec, sep='\t')
    cells = list(dict.fromkeys(spec.cell))
    versions = list(dict.fromkeys(spec.version))
    mode = anchor_mode(args.anchors)
    anc = [(c, int(x)) for c, pos in read_anchors(args.anchors).items() for x in pos]
    rng = np.random.default_rng(0)
    anc = [anc[i] for i in sorted(rng.choice(len(anc), min(args.n_anchors, len(anc)), replace=False))]

    vals, rows = {}, []
    for r in spec.itertuples():
        v = anchor_values(r.path, anc, mode)
        bg = background(r.path)
        vals[(r.cell, r.version)] = v
        top = np.nanmax(v)
        rows.append({'cell': r.cell, 'version': r.version, 'anchor_median': float(np.nanmedian(v)),
                     'background_median': bg, 'anchor_over_background': float(np.nanmedian(v)) / bg if bg else np.nan,
                     'frac_anchors_at_max': float(np.mean(v >= 0.999 * top)), 'path': r.path})
        print(f'[compare] {r.cell:10s} {r.version:22s} anchor median {rows[-1]["anchor_median"]:9.3f}  '
              f'background {bg:8.4f}  at-max {rows[-1]["frac_anchors_at_max"]:.3f}', flush=True)
    summ = pd.DataFrame(rows)
    sd = summ.groupby('version').anchor_median.apply(lambda s: float(np.std(np.log2(s))))
    summ['sd_log2_anchor_median_across_cells'] = summ.version.map(sd)
    summ.to_csv(os.path.join(args.out, 'summary.tsv'), sep='\t', index=False)

    # anchor-level distributions
    fig, axes = plt.subplots(1, len(versions), figsize=(3.4 * len(versions), 3.8), squeeze=False)
    for j, v in enumerate(versions):
        ax = axes[0, j]
        have = [c for c in cells if (c, v) in vals]
        data = [np.log10(np.clip(vals[(c, v)], 1e-3, None)) for c in have]
        ax.boxplot(data, showfliers=False, widths=0.6)
        for k, c in enumerate(have):
            bg = summ[(summ.cell == c) & (summ.version == v)].background_median.iloc[0]
            ax.scatter([k + 1], [np.log10(max(bg, 1e-3))], marker='_', s=200, color='#d1495b', zorder=3)
        ax.set_xticks(range(1, len(have) + 1))
        ax.set_xticklabels(have, rotation=45, ha='right', fontsize=8)
        ax.set_title(f'{v}\nSD log2 median across cells {sd[v]:.2f}', fontsize=9)
        ax.set_ylabel('log10 anchor value (red: background median)' if j == 0 else '', fontsize=8)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    fig.suptitle(f'{args.label} anchor-site levels ({len(anc)} anchors)', fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_anchor_levels.png'), dpi=180)
    plt.close(fig)

    # cross-cell scatter: every pair of cells sharing a version, per version
    pairs = list(itertools.combinations(cells, 2))
    agree = {v: [] for v in versions}
    for v in versions:
        for a, b in pairs:
            if (a, v) in vals and (b, v) in vals:
                agree[v].append(spearmanr(vals[(a, v)], vals[(b, v)], nan_policy='omit')[0])
    show = pairs[:3]
    fig, axes = plt.subplots(len(show), len(versions), figsize=(3.0 * len(versions), 3.0 * len(show)), squeeze=False)
    for i, (a, b) in enumerate(show):
        for j, v in enumerate(versions):
            ax = axes[i, j]
            if (a, v) in vals and (b, v) in vals:
                x, y = vals[(a, v)], vals[(b, v)]
                ax.scatter(np.clip(x, 1e-3, None), np.clip(y, 1e-3, None), s=2, alpha=0.3, color=PALETTE[j % len(PALETTE)],
                           rasterized=True)
                ax.set_xscale('log'); ax.set_yscale('log')
                lo, hi = np.nanpercentile(np.r_[x, y], [1, 99.9])
                ax.plot([max(lo, 1e-3), hi], [max(lo, 1e-3), hi], color='gray', lw=0.8)
                ax.set_title(f'{v}: rho {spearmanr(x, y, nan_policy="omit")[0]:.2f}', fontsize=8)
            else:
                ax.axis('off')
            ax.set_xlabel(a, fontsize=8); ax.set_ylabel(b, fontsize=8)
            ax.tick_params(labelsize=7)
    fig.suptitle(f'{args.label} anchor values, cell vs cell; mean rho over all pairs: '
                 + ', '.join(f'{v} {np.mean(agree[v]):.2f}' for v in versions if agree[v]), fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(args.out, 'fig_cross_cell.png'), dpi=180)
    plt.close(fig)
    pd.DataFrame([{'version': v, 'mean_pairwise_spearman': float(np.mean(agree[v])) if agree[v] else np.nan,
                   'n_pairs': len(agree[v])} for v in versions]).to_csv(os.path.join(args.out, 'cross_cell.tsv'),
                                                                        sep='\t', index=False)
    for locus in args.loci:
        plot_locus(spec, cells, versions, locus, os.path.join(args.out, 'fig_loci_' + re.sub(r'[:\-,]', '_', locus)))
    print(f'[compare] -> {args.out}')


if __name__ == '__main__':
    main()
