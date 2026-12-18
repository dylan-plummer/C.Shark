"""Benchmark a layer-2 RAD21 checkpoint across cell types (foundation-model data).

    python -m cshark.inference.benchmark_layer2 \\
        --checkpoint checkpoints/layer2_foundation_4_cell_lines_RAD21.ckpt \\
        --data-root /home/dmp131/cshark_local/foundation_model_data/data \\
        --out benchmarks/layer2_foundation/mse_s2077

Every cell in --cells (default: all cells under DATA_ROOT/hg38) is predicted on
the held-out chromosomes (--chroms; chr10 = val, chr15 = test -- neither is
trained on) and tagged by its role in the checkpoint:

  train    in the checkpoint's --celltypes (chromosome hold-out only)
  heldout  in its --heldout-celltypes: never trained on, but scored on chr10
           during training (not used for checkpoint selection)
  unseen   neither (e.g. MCF-7): never touched

Two baselines are scored with the same metrics, so a run is judged by what it
adds over them:

  train_mean  mean measured RAD21 of the training cells (leave-one-out for a
              training cell) -- "constitutive cohesin, no cell specificity"
  ctcf        the cell's own measured CTCF -- "RAD21 follows CTCF"

Metrics (metrics.tsv, long format: model x cell x chrom x metric):

  pearson_<bp>       track Pearson of linear signal at 32 bp .. 10 kb
  spearman_1kb       track Spearman at 1 kb
  mse_log1p          MSE of log1p signal at model resolution (not for ctcf)
  peak_spearman      log1p peak strength at the union of every cell's measured
  peak_pearson       peaks -- includes sites absent in this cell
  peak_auprc/auroc   present (>= --peak-height) vs absent (< --absent-height)
                     at those sites: cell-specific occupancy
  peak_sum_ratio     sum of predicted / measured signal (mean over +/- 320 bp) at
                     the union sites: peak calibration (1 = calibrated).  Use
                     this one -- the two below select on the measured value, so
                     regression to the mean biases them low for any imperfect model
  peak_height_ratio  median predicted / measured height at measured peaks, and
  peak_loglog_slope  the log-log slope there (1 = calibrated peak heights)
  bg_ratio           predicted / measured mean over 1 kb bins with no RAD21 in
                     any cell (1 = calibrated background)
  diff_pearson       predicted vs measured log2 ratio between this cell and each
  diff_auroc         other cell at sites peaked in either (mean over partners);
                     auroc: direction of the |log2FC| >= 1 sites

diff.tsv has the per-pair values.  preds/<cell>_<chrom>.npz keep the predicted
and measured tracks at model resolution, and loci.tsv the gallery loci (chosen
from measured data only, so every run is drawn at the same places);
compare_layer2_benchmarks.py lines runs up from these.

Figures: fig_overview (headline metrics per cell, baselines as markers),
fig_resolution, fig_peaks (measured vs predicted peak strength),
fig_differential (held-out/unseen vs training cells), fig_loci_*.
"""
import os
import json
import argparse
import warnings
import itertools

import numpy as np
import pandas as pd
import pyBigWig
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score

from cshark.data.data_feature import SequenceFeature, bigwig_values
from cshark.inference.utils.hierarchical_utils import load_hierarchical_rad21_predictor, raw_1d_to_linear

WINDOW = 2097152
PEAK_BP = 128                      # peak calling / site strength resolution
RES_BP = [32, 128, 1000, 10000]    # track-correlation resolutions (>= model bin)
SPLITS = ['train', 'heldout', 'unseen']
MODELS = ['model', 'train_mean', 'ctcf']

# Reference palette (dataviz skill).  Runs take the categorical slots in fixed
# order (a single run is slot 1, blue); both baselines and measured signal are
# neutral inks told apart by marker shape / line style, so they never collide
# with a run's colour in compare_layer2_benchmarks.py.
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
GRAY, INK, MUTED = '#8c8b86', '#3d3c39', '#b9b8b2'
DARK = '#55544f'
RUN_COLORS = [BLUE, ORANGE, AQUA, '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
MODEL_STYLE = {'model': dict(color=BLUE, label='model'),
               'train_mean': dict(color='#a3a29c', label='baseline: training-cell mean'),
               'ctcf': dict(color=DARK, label='baseline: own CTCF')}


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--data-root', required=True, help='Directory holding hg38/<cell>/genomic_features.')
    p.add_argument('--assembly', default='hg38')
    p.add_argument('--out', required=True)
    p.add_argument('--label', default=None, help='Run name in figures (default: checkpoint run_name/file name).')
    p.add_argument('--cells', nargs='+', default=None)
    p.add_argument('--chroms', nargs='+', default=['chr10', 'chr15'])
    p.add_argument('--primary-chrom', default='chr15', help='Chromosome the overview figures show (test chrom).')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--device', default=None)
    p.add_argument('--peak-height', type=float, default=2.0,
                   help='Measured peak / "present" threshold, calibrated units (background ~0.1, anchors ~8).')
    p.add_argument('--absent-height', type=float, default=0.5)
    p.add_argument('--pseudocount', type=float, default=0.5, help='For log2 ratios, calibrated units.')
    p.add_argument('--n-loci', type=int, default=6)
    p.add_argument('--reuse-preds', action='store_true', help='Reuse preds/*.npz from an earlier run of this out dir.')
    return p


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def read_mask(path, chrom, n_bins, bin_bp):
    """True for bins outside centromere/telomere gaps (centrotelo.bed)."""
    ok = np.ones(n_bins, bool)
    if os.path.exists(path):
        for line in open(path):
            c, s, e, *_ = line.split()
            if c == chrom:
                ok[int(s) // bin_bp:int(e) // bin_bp + 1] = False
    return ok


def binned(path, chrom, n_bins, bin_bp):
    out = np.empty(n_bins, np.float32)
    step = (WINDOW // bin_bp) * bin_bp
    with pyBigWig.open(path) as bw:
        for s in range(0, n_bins * bin_bp, step):
            e = min(s + step, n_bins * bin_bp)
            v = np.nan_to_num(bigwig_values(bw, chrom, s, e), nan=0.0)
            out[s // bin_bp:e // bin_bp] = v.reshape(-1, bin_bp).mean(1)
    return out


class Layer2Predictor:
    def __init__(self, checkpoint, device):
        self.model, _, _, _ = load_hierarchical_rad21_predictor(checkpoint, device=device)
        self.model.eval()
        self.hp = dict(torch.load(checkpoint, map_location='cpu', weights_only=False)['hyper_parameters'])
        self.feats = [f for f in self.hp['input_features'] if f != 'rad21']
        self.log_in = self.hp.get('bigwig_log_transform', True)
        self.n_out = self.hp.get('target_1d_size', 65536)
        self.bin_bp = WINDOW // self.n_out
        self.no_seq = bool(self.hp.get('layer2_no_seq', False))
        self.loss = self.hp.get('target_loss') or 'mse_log1p'
        self.device = device

    def chrom(self, feat_dir, seq_path, chrom, size, batch_size):
        """Linear prediction per model bin over ``chrom`` (central halves of
        half-overlapping 2 Mb windows; the tail gets its own window)."""
        n_bins = size // self.bin_bp
        starts = list(range(0, size - WINDOW + 1, WINDOW // 2))
        tail = (size - WINDOW) // self.bin_bp * self.bin_bp
        if starts and starts[-1] < tail:
            starts.append(tail)
        out = np.full(n_bins, np.nan, np.float32)
        seq = None if self.no_seq else SequenceFeature(path=seq_path)
        bws = [pyBigWig.open(os.path.join(feat_dir, f'{f}.bw')) for f in self.feats]
        q = self.n_out // 4
        try:
            for b in range(0, len(starts), batch_size):
                chunk = starts[b:b + batch_size]
                xs = []
                for ws in chunk:
                    tr = [np.nan_to_num(bigwig_values(bw, chrom, ws, ws + WINDOW), nan=0.0).astype(np.float32)
                          for bw in bws]
                    if self.log_in:
                        tr = [np.log1p(np.clip(t, 0, None)) for t in tr]
                    oh = (np.zeros((WINDOW, 5), np.float32) if seq is None
                          else seq.get(ws, ws + WINDOW).astype(np.float32))
                    xs.append(np.concatenate([oh, np.stack(tr, 1)], 1))
                with torch.no_grad():
                    raw = self.model(torch.from_numpy(np.stack(xs)).to(self.device))['1d'][:, :, 0].float()
                    y = np.clip(raw_1d_to_linear(raw, self.loss).cpu().numpy(), 0, None)
                for j, ws in enumerate(chunk):
                    k = b + j
                    lo = 0 if k == 0 else q
                    hi = self.n_out if k == len(starts) - 1 else self.n_out - q
                    b0 = ws // self.bin_bp
                    out[b0 + lo:b0 + hi] = y[j, lo:hi]
        finally:
            for bw in bws:
                bw.close()
        return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def coarsen(v, f):
    n = len(v) // f * f
    if f <= 1:
        return v
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)       # all-NaN bins (gaps) stay NaN
        return np.nanmean(v[:n].reshape(-1, f), 1)


def corr(x, y, kind='pearson'):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return np.nan
    return float((pearsonr if kind == 'pearson' else spearmanr)(x[ok], y[ok])[0])


def union_sites(meas128, valid128, height):
    """Summits (128 bp bins) of every cell's measured track, merged within 512 bp."""
    allp, strength = [], np.zeros(len(valid128), np.float32)
    for v in meas128.values():
        v = np.where(valid128, np.nan_to_num(v), 0)
        allp.append(find_peaks(v, height=height, distance=8)[0])
        strength = np.maximum(strength, v)
    keep = []
    for i in np.unique(np.concatenate(allp)) if allp else []:
        if keep and i - keep[-1] < 4:
            if strength[i] > strength[keep[-1]]:
                keep[-1] = i
        else:
            keep.append(i)
    keep = np.array(keep, int)
    return keep[(keep >= 2) & (keep < len(valid128) - 2)]


def site_mean(v128, sites):
    return np.nanmean(np.stack([v128[sites + d] for d in range(-2, 3)], 1), 1)


def site_strength(v128, sites):
    win = np.stack([v128[sites + d] for d in range(-2, 3)], 1)
    return np.nanmax(win, 1)


def track_metrics(pred, meas, valid, bin_bp, with_mse):
    m = {}
    p, y = np.where(valid, pred, np.nan), np.where(valid, meas, np.nan)
    for bp in RES_BP:
        if bp >= bin_bp:
            f = bp // bin_bp
            m[f'pearson_{bp}bp'] = corr(coarsen(p, f), coarsen(y, f))
    m['spearman_1kb'] = corr(coarsen(p, 1000 // bin_bp), coarsen(y, 1000 // bin_bp), 'spearman')
    if with_mse:
        ok = np.isfinite(p) & np.isfinite(y)
        m['mse_log1p'] = float(np.mean((np.log1p(p[ok]) - np.log1p(y[ok])) ** 2))
    return m


def peak_metrics(ps, ys, args):
    m = {'peak_pearson': corr(np.log1p(ps), np.log1p(ys)), 'peak_spearman': corr(ps, ys, 'spearman'),
         'n_sites': int(len(ys))}
    present, absent = ys >= args.peak_height, ys < args.absent_height
    if present.sum() > 10:
        # calibration of peak heights (1 = predicted peaks as tall as measured)
        m['peak_height_ratio'] = float(np.median(ps[present] / ys[present]))
        m['peak_loglog_slope'] = float(np.polyfit(np.log(ys[present]), np.log(ps[present] + 1e-3), 1)[0])
    sel = present | absent
    if present.sum() and absent.sum():
        m['peak_auroc'] = float(roc_auc_score(present[sel], ps[sel]))
        m['peak_auprc'] = float(average_precision_score(present[sel], ps[sel]))
        m['peak_frac_present'] = float(present[sel].mean())
    return m


def diff_metrics(pa, pb, ya, yb, args):
    pc = args.pseudocount
    sel = np.maximum(ya, yb) >= args.peak_height
    lm = np.log2((ya[sel] + pc) / (yb[sel] + pc))
    lp = np.log2((pa[sel] + pc) / (pb[sel] + pc))
    out = {'diff_pearson': corr(lp, lm), 'n_sites': int(sel.sum())}
    d = np.abs(lm) >= 1
    if d.sum() > 10 and 0 < (lm[d] > 0).mean() < 1:
        out['diff_auroc'] = float(roc_auc_score(lm[d] > 0, lp[d]))
        out['n_diff'] = int(d.sum())
    return out, lm, lp


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def despine(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=7, colors=INK)
    ax.grid(axis='y', color='#ececea', lw=0.6)
    ax.set_axisbelow(True)


def split_bands(ax, cells, roles):
    """Light bands + labels marking train / heldout / unseen groups along x."""
    i = 0
    for s in SPLITS:
        n = sum(roles[c] == s for c in cells)
        if n:
            if s != 'train':
                ax.axvspan(i - 0.5, i + n - 0.5, color='#f4f3ef', zorder=0)
            ax.text(i + (n - 1) / 2, 1.02, s, transform=ax.get_xaxis_transform(), ha='center', va='bottom',
                    fontsize=7, color=MUTED)
            i += n


MARKERS = {'model': dict(marker='o', s=46), 'train_mean': dict(marker='s', s=26), 'ctcf': dict(marker='D', s=24)}


def metric_ylim(ax, values, top=1.0):
    v = np.asarray([x for x in values if np.isfinite(x)])
    if len(v):
        lo, hi = v.min(), v.max()
        pad = max(0.01 if top else 0.0, (hi - lo) * 0.08)
        ymin = lo - pad if lo - pad > 0 or lo < 0 else 0.0      # non-negative metrics never dip below 0
        ax.set_ylim(ymin, min(top + 0.005, hi + pad) if top else hi + pad)


def plot_overview(df, cells, roles, chrom, label, path):
    """Dot plot: one column per cell, model vs both baselines (axis zoomed to the data)."""
    metrics = [('pearson_1000bp', 'track Pearson (1 kb)'), ('peak_spearman', 'peak strength Spearman'),
               ('peak_auprc', 'peak present vs absent (AUPRC)'), ('diff_pearson', 'cell-vs-cell log2FC Pearson')]
    d = df[df.chrom == chrom]
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.4 * len(metrics), 3.6))
    x = np.arange(len(cells))
    for ax, (m, title) in zip(axes, metrics):
        split_bands(ax, cells, roles)
        allv = []
        for name in ['train_mean', 'ctcf', 'model']:
            v = [d[(d.model == name) & (d.cell == c) & (d.metric == m)].value.mean() for c in cells]
            allv += v
            ax.scatter(x, v, color=MODEL_STYLE[name]['color'], label=MODEL_STYLE[name]['label'], zorder=3,
                       edgecolors='white', linewidths=0.8, **MARKERS[name])
        ax.set_xticks(x)
        ax.set_xticklabels(cells, rotation=40, ha='right', fontsize=7)
        ax.set_xlim(-0.6, len(cells) - 0.4)
        metric_ylim(ax, allv)
        ax.set_title(title, fontsize=9, color=INK, pad=14)
        despine(ax)
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l_[::-1], fontsize=7.5, frameon=False, loc='lower center', ncol=3)
    fig.suptitle(f'{label}: RAD21 on {chrom} (never trained on)', fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def repel(ys, gap):
    """Shift sorted label positions apart by at least ``gap`` (keeps order)."""
    order = np.argsort(ys)
    out = np.array(ys, float)
    for k in range(1, len(order)):
        a, b = order[k - 1], order[k]
        out[b] = max(out[b], out[a] + gap)
    return out


def plot_resolution(df, cells, roles, chrom, label, path):
    d = df[(df.chrom == chrom) & df.metric.str.startswith('pearson_')]
    fig, axes = plt.subplots(1, len(SPLITS), figsize=(10, 3.2), sharey=True)
    for ax, s in zip(axes, SPLITS):
        cs = [c for c in cells if roles[c] == s]
        ends = []
        for name in MODELS:
            for c in cs:
                r = d[(d.model == name) & (d.cell == c)].copy()
                r['bp'] = r.metric.str.extract(r'pearson_(\d+)bp')[0].astype(int)
                r = r.sort_values('bp')
                ax.plot(r.bp, r.value, marker='o', ms=3, lw=1.6 if name == 'model' else 1.0,
                        ls={'model': '-', 'ctcf': '--', 'train_mean': ':'}[name], color=MODEL_STYLE[name]['color'],
                        alpha=0.9,
                        label=MODEL_STYLE[name]['label'] if c == cs[0] else None)
                if name == 'model':
                    ends.append((c, r.bp.iloc[-1], r.value.iloc[-1]))
        if ends:
            lo, hi = ax.get_ylim()
            ys = repel([e[2] for e in ends], (hi - lo) * 0.045)
            for (c, bx, by), ly in zip(ends, ys):
                ax.annotate(c, (bx, by), xytext=(bx * 1.25, ly), fontsize=6.5, color=INK, va='center',
                            arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.5) if abs(ly - by) > 1e-9 else None)
        ax.set_xscale('log')
        ax.set_xlim(right=RES_BP[-1] * 4)
        ax.set_title(f'{s} cells', fontsize=9, color=INK)
        ax.set_xlabel('bin size (bp)', fontsize=8)
        despine(ax)
    axes[0].set_ylabel('track Pearson', fontsize=8)
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, fontsize=7.5, frameon=False, loc='lower center', ncol=3)
    fig.suptitle(f'{label}: track correlation vs resolution, {chrom}', fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.92))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_peaks(store, cells, roles, chrom, label, path):
    fig, axes = plt.subplots(1, len(cells), figsize=(2.3 * len(cells), 2.6), sharex=True, sharey=True)
    for ax, c in zip(np.atleast_1d(axes), cells):
        y, p = store[(c, chrom)]['site_meas'], store[(c, chrom)]['site_pred']
        ax.hexbin(np.log1p(y), np.log1p(p), gridsize=40, bins='log', cmap='Blues', mincnt=1, linewidths=0)
        lim = np.log1p(max(np.nanmax(y), np.nanmax(p)))
        ax.plot([0, lim], [0, lim], color=GRAY, lw=0.8)
        ax.set_title(f'{c} ({roles[c]})\nSpearman {corr(p, y, "spearman"):.2f}', fontsize=8, color=INK)
        ax.set_xlabel('measured log1p', fontsize=7)
        despine(ax)
    np.atleast_1d(axes)[0].set_ylabel('predicted log1p', fontsize=7)
    fig.suptitle(f'{label}: peak strength at all cells\' RAD21 sites, {chrom}', fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_differential(pairs, cells, roles, chrom, label, path):
    tests = [c for c in cells if roles[c] != 'train']
    trains = [c for c in cells if roles[c] == 'train']
    if not tests or not trains:
        return
    fig, axes = plt.subplots(len(tests), len(trains), figsize=(2.4 * len(trains), 2.4 * len(tests)),
                             squeeze=False, sharex=True, sharey=True)
    for i, a in enumerate(tests):
        for j, b in enumerate(trains):
            ax = axes[i, j]
            rec = pairs.get((a, b, chrom))
            if rec is None:
                ax.axis('off')
                continue
            lm, lp, lc = rec['model']['lm'], rec['model']['lp'], rec['ctcf']['lp']
            ax.hexbin(lm, lp, gridsize=40, bins='log', cmap='Blues', mincnt=1, linewidths=0, extent=(-6, 6, -6, 6))
            ax.axhline(0, color=MUTED, lw=0.6)
            ax.axvline(0, color=MUTED, lw=0.6)
            ax.plot([-6, 6], [-6, 6], color=GRAY, lw=0.8)
            ax.set_title(f'{a} / {b}\nr model {corr(lp, lm):.2f} | CTCF {corr(lc, lm):.2f}', fontsize=7.5,
                         color=INK)
            despine(ax)
            if i == len(tests) - 1:
                ax.set_xlabel('measured log2 ratio', fontsize=7)
            if j == 0:
                ax.set_ylabel('predicted log2 ratio', fontsize=7)
    fig.suptitle(f'{label}: cell-specific RAD21 (held-out/unseen vs training cells), {chrom}', fontsize=10,
                 color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def pick_loci(meas128, valid128, sites, cells, chrom, n, span=400_000):
    """Loci centred on the most cell-variable sites (measured data only), >= 5 Mb apart."""
    if not len(sites):
        return []
    y = np.stack([site_strength(np.nan_to_num(meas128[c]), sites) for c in cells])
    score = np.log1p(y).std(0) * np.log1p(y).max(0)
    loci = []
    for i in np.argsort(-score):
        centre = int(sites[i]) * PEAK_BP
        if all(abs(centre - l[1] - span // 2) > 5_000_000 for l in loci):
            s = max(0, centre - span // 2)
            if valid128[s // PEAK_BP:(s + span) // PEAK_BP].all():
                loci.append((chrom, s, s + span))
        if len(loci) == n:
            break
    return loci


def plot_locus(locus, tracks, cells, roles, path, run_preds=None):
    """Rows = cells; measured (filled) with each run's prediction (line) on one y-axis per row."""
    chrom, s, e = locus
    fig, axes = plt.subplots(len(cells), 1, figsize=(8, 0.95 * len(cells) + 1), sharex=True)
    runs = run_preds or {'model': tracks}
    for ax, c in zip(np.atleast_1d(axes), cells):
        meas, bin_bp = tracks[c]['meas'], tracks[c]['bin_bp']
        i0, i1 = s // bin_bp, e // bin_bp
        f = max(1, (i1 - i0) // 2500)             # ~2,500 display bins (160 bp for a 400 kb locus)
        x = (np.arange(i0, i1 - (i1 - i0) % f, f) * bin_bp + f * bin_bp / 2) / 1e6
        y = coarsen(meas[i0:i1], f)
        ax.fill_between(x, 0, y, color='#a3a29c', lw=0, step='mid', label='measured')
        top = np.nanmax(y)
        for k, (name, rp) in enumerate(runs.items()):
            p = coarsen(rp[c]['pred'][i0:i1], f)
            ax.plot(x, p, color=RUN_COLORS[k % len(RUN_COLORS)], lw=0.8, alpha=0.9, label=name)
            top = max(top, np.nanmax(p))
        ax.set_ylim(0, top * 1.05 if top > 0 else 1)
        ax.set_ylabel(f'{c}\n{roles[c]}', fontsize=7, rotation=0, ha='right', va='center', color=INK)
        despine(ax)
        ax.grid(False)
    h, l_ = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l_, fontsize=7, frameon=False, ncol=len(runs) + 1, loc='upper center',
               bbox_to_anchor=(0.5, 0.975))
    np.atleast_1d(axes)[-1].set_xlabel(f'{chrom} (Mb)', fontsize=8)
    fig.suptitle(f'RAD21 {chrom}:{s:,}-{e:,}  (y-axis per cell)', fontsize=10, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    args = build_parser().parse_args()
    os.makedirs(os.path.join(args.out, 'preds'), exist_ok=True)
    root = os.path.join(args.data_root, args.assembly)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    pred = Layer2Predictor(args.checkpoint, device)
    hp = pred.hp
    label = args.label or hp.get('run_name') or os.path.splitext(os.path.basename(args.checkpoint))[0]
    train = list(hp.get('dataset_celltypes') or [])
    heldout = list(hp.get('heldout_celltypes') or [])
    cells = args.cells or sorted(d for d in os.listdir(root)
                                 if os.path.isfile(os.path.join(root, d, 'genomic_features', 'rad21.bw')))
    roles = {c: 'train' if c in train else 'heldout' if c in heldout else 'unseen' for c in cells}
    cells = sorted(cells, key=lambda c: (SPLITS.index(roles[c]), c))
    leak = [c for c in args.chroms if c not in ('chr10', 'chr15')]
    meta = {'label': label, 'checkpoint': os.path.abspath(args.checkpoint), 'epoch': None,
            'target_loss': pred.loss, 'seed': hp.get('run_seed'), 'roles': roles, 'chroms': args.chroms,
            'primary_chrom': args.primary_chrom, 'bin_bp': pred.bin_bp, 'input_features': pred.feats,
            'layer2_no_seq': pred.no_seq, 'layer2_clean_target': hp.get('layer2_clean_target'),
            'checkpoint_metric': hp.get('checkpoint_metric'), 'data_root': os.path.abspath(args.data_root),
            'peak_height': args.peak_height, 'absent_height': args.absent_height, 'pseudocount': args.pseudocount}
    meta['epoch'] = torch.load(args.checkpoint, map_location='cpu', weights_only=False).get('epoch')
    with open(os.path.join(args.out, 'meta.json'), 'w') as fh:
        json.dump(meta, fh, indent=2)
    print(f'[layer2-bench] {label}: loss {pred.loss}, {pred.bin_bp} bp bins, epoch {meta["epoch"]}; '
          + ', '.join(f'{c} ({roles[c]})' for c in cells)
          + (f'. WARNING: {leak} are training chromosomes for the train cells.' if leak else ''))

    rows, pair_rows, store, pairs, loci = [], [], {}, {}, []
    bin_bp, f128 = pred.bin_bp, PEAK_BP // pred.bin_bp
    for chrom in args.chroms:
        with pyBigWig.open(os.path.join(root, cells[0], 'genomic_features', 'rad21.bw')) as bw:
            size = bw.chroms()[chrom]
        n_bins = size // bin_bp
        valid = read_mask(os.path.join(root, 'centrotelo.bed'), chrom, n_bins, bin_bp)
        tracks = {}
        for c in cells:
            fd = os.path.join(root, c, 'genomic_features')
            npz = os.path.join(args.out, 'preds', f'{c}_{chrom}.npz')
            if args.reuse_preds and os.path.exists(npz):
                z = np.load(npz)
                p, y, ct = z['pred'].astype(np.float32), z['meas'].astype(np.float32), z['ctcf'].astype(np.float32)
            else:
                print(f'[layer2-bench] predicting {c} {chrom}', flush=True)
                p = pred.chrom(fd, os.path.join(root, 'dna_sequence', f'{chrom}.fa.gz'), chrom, size, args.batch_size)
                y = binned(os.path.join(fd, 'rad21.bw'), chrom, n_bins, bin_bp)
                ct = binned(os.path.join(fd, 'ctcf.bw'), chrom, n_bins, bin_bp)
                np.savez_compressed(npz, pred=p.astype(np.float16), meas=y.astype(np.float16),
                                    ctcf=ct.astype(np.float16), bin_bp=bin_bp)
            tracks[c] = {'pred': p, 'meas': y, 'ctcf': ct, 'bin_bp': bin_bp}
        ok = valid & np.all([np.isfinite(tracks[c]['pred']) for c in cells], 0)
        # background: 1 kb bins where no cell has any RAD21 signal (>= 1)
        f1k = max(1, 1000 // bin_bp)
        bg1k = coarsen(ok.astype(np.float32), f1k) == 1
        bg1k &= np.max([coarsen(tracks[c]['meas'], f1k) for c in cells], 0) < 1.0
        trains = [c for c in cells if roles[c] == 'train']
        for c in cells:
            others = [t for t in trains if t != c]
            tracks[c]['train_mean'] = np.mean([tracks[t]['meas'] for t in others], 0) if others else \
                np.full(n_bins, np.nan, np.float32)
        # sites: union of every cell's measured peaks
        meas128 = {c: coarsen(tracks[c]['meas'], f128) for c in cells}
        valid128 = coarsen(ok.astype(np.float32), f128) == 1
        sites = union_sites(meas128, valid128, args.peak_height)
        site = {}
        for c in cells:
            for name, key in (('model', 'pred'), ('train_mean', 'train_mean'), ('ctcf', 'ctcf')):
                v = tracks[c][key]
                if not np.isfinite(v).any():      # train_mean of the only training cell: no other cell to average
                    continue
                site[(c, name)] = site_strength(coarsen(v, f128), sites)
                m = track_metrics(v, tracks[c]['meas'], ok, bin_bp, with_mse=(name != 'ctcf'))
                mb = coarsen(tracks[c]['meas'], f1k)[bg1k].mean()
                m['bg_ratio'] = float(coarsen(v, f1k)[bg1k].mean() / mb) if mb > 0 else np.nan
                m.update(peak_metrics(site[(c, name)], site_strength(meas128[c], sites), args))
                if len(sites):
                    sm = site_mean(meas128[c], sites).sum()
                    m['peak_sum_ratio'] = float(site_mean(coarsen(v, f128), sites).sum() / sm) if sm > 0 else np.nan
                rows += [{'model': name, 'cell': c, 'role': roles[c], 'chrom': chrom, 'metric': k, 'value': v_}
                         for k, v_ in m.items()]
            store[(c, chrom)] = {'site_meas': site_strength(meas128[c], sites), 'site_pred': site[(c, 'model')]}
        for a, b in itertools.permutations(cells, 2):
            ya, yb = store[(a, chrom)]['site_meas'], store[(b, chrom)]['site_meas']
            rec = {}
            for name in MODELS:
                if name == 'train_mean':      # identical for every held-out cell: no differential signal
                    continue
                dm, lm, lp = diff_metrics(site[(a, name)], site[(b, name)], ya, yb, args)
                rec[name] = {'lm': lm, 'lp': lp}
                pair_rows.append({'model': name, 'cell': a, 'partner': b, 'role': roles[a],
                                  'partner_role': roles[b], 'chrom': chrom, **dm})
            pairs[(a, b, chrom)] = rec
        print(f'[layer2-bench] {chrom}: {len(sites)} union sites', flush=True)
        if chrom == args.primary_chrom:
            loci = pick_loci(meas128, valid128, sites, cells, chrom, args.n_loci)
            for i, lc in enumerate(loci):
                plot_locus(lc, tracks, cells, roles, os.path.join(args.out, f'fig_loci_{i}_{lc[0]}_{lc[1]}.png'),
                           run_preds={label: tracks})

    pdf = pd.DataFrame(pair_rows)
    pdf.to_csv(os.path.join(args.out, 'diff.tsv'), sep='\t', index=False)
    # per-cell differential summary: mean over partners
    for (name, c, chrom), g in pdf.groupby(['model', 'cell', 'chrom']):
        for k in ('diff_pearson', 'diff_auroc'):
            if k in g:
                rows.append({'model': name, 'cell': c, 'role': roles[c], 'chrom': chrom, 'metric': k,
                             'value': float(g[k].mean())})
    df = pd.DataFrame(rows)
    df.insert(0, 'run', label)
    df.to_csv(os.path.join(args.out, 'metrics.tsv'), sep='\t', index=False)
    pd.DataFrame(loci, columns=['chrom', 'start', 'end']).to_csv(os.path.join(args.out, 'loci.tsv'), sep='\t',
                                                                 index=False)

    pc = args.primary_chrom if args.primary_chrom in args.chroms else args.chroms[-1]
    plot_overview(df, cells, roles, pc, label, os.path.join(args.out, 'fig_overview.png'))
    plot_resolution(df, cells, roles, pc, label, os.path.join(args.out, 'fig_resolution.png'))
    plot_peaks(store, cells, roles, pc, label, os.path.join(args.out, 'fig_peaks.png'))
    plot_differential(pairs, cells, roles, pc, label, os.path.join(args.out, 'fig_differential.png'))

    key = ['pearson_1000bp', 'peak_spearman', 'peak_auprc', 'diff_pearson', 'diff_auroc', 'mse_log1p',
           'peak_sum_ratio', 'peak_height_ratio', 'bg_ratio']
    summ = (df[df.metric.isin(key)].groupby(['chrom', 'role', 'model', 'metric']).value.mean()
            .unstack('metric').reindex(columns=key))
    summ.to_csv(os.path.join(args.out, 'summary.tsv'), sep='\t')
    with pd.option_context('display.width', 200, 'display.precision', 3):
        print(summ)
    print(f'[layer2-bench] -> {args.out}')


if __name__ == '__main__':
    main()
