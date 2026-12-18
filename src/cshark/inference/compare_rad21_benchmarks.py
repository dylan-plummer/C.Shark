"""Compare evaluate_rad21_ctcf_ko runs, e.g. models of different output resolution.

    python -m cshark.inference.compare_rad21_benchmarks \\
        --runs benchmarks/.../no_DNA_16bp="16 bp" benchmarks/.../no_DNA_32bp="32 bp" \\
        --out benchmarks/rad21_ctcf_ko/resolution/compare

Runs should share ``--chroms``, ``--eval-bin-bp`` and ``--fine-bin-bp`` so they
are scored on one peak set; this is checked.  Writes:

  comparison.tsv   one row per run: peak benchmark + WT resolution metrics
  fig_resolution   (a) WT correlation near peaks vs scale; (b) each model's
                   16 bp-grid score against the ceiling a perfect model of that
                   output resolution could reach on this data; (c) summit
                   placement vs the CTCF-input summit; (d) mean peak profile
  fig_peaks        example strong WT peaks, experiment vs every model
"""
import os
import json
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PALETTE = ['#d1495b', '#3a4fbf', '#2a9d8f', '#f5a623', '#7b2cbf', '#555555']


def load(run):
    path, _, label = run.partition('=')
    with open(os.path.join(path, 'metrics.json')) as f:
        m = json.load(f)
    fine = pd.read_csv(os.path.join(path, 'fine.tsv'), sep='\t')
    prof = np.load(os.path.join(path, 'fine_profiles.npz'))
    refine(fine, prof['profiles'], int(prof['fine_bin_bp']))
    return {'label': label or m['label'], 'm': m, 'fine': fine, 'prof': prof}


def refine(fine, profiles, fb):
    """Recompute summit placement and widths from the saved profiles (rows are
    in the same order), so every run is measured with the current definitions
    -- runs written before the plateau-centre summit used argmax."""
    from cshark.inference.evaluate_rad21_ctcf_ko import summit_center, fwhm_bins, NORM_CAP
    out = []
    for e, p, c in profiles:
        ec = summit_center(e)
        out.append(((summit_center(p) - ec) * fb, (summit_center(c) - ec) * fb, bool(e.max() >= 0.999 * NORM_CAP),
                    fwhm_bins(e, int(e.argmax())) * fb, fwhm_bins(p, int(p.argmax())) * fb))
    cols = ['pred_offset_bp', 'ctcf_offset_bp', 'exp_clipped', 'exp_fwhm_bp', 'pred_fwhm_bp']
    fine[cols] = pd.DataFrame(out, columns=cols, index=fine.index)


def row(r):
    m, fs = r['m'], r['m']['fine_scale']
    arms = m['arms']
    ms = fs['multiscale_pearson_log1p']
    f = r['fine']
    st = f[f.exp_wt >= f.exp_wt.median()]
    po, co = st.pred_offset_bp.abs(), st.ctcf_offset_bp.abs()
    out = {'run': r['label'], 'model_bin_bp': m['model_bin_bp'], 'eval_bin_bp': m['bin_bp'],
           'n_peaks': m['n_peaks'], 'wt_peak_r2': m['wt_peaks']['r2']}
    for a, tag in (('ko', 'sim'), ('koexp', 'meas')):
        if a in arms:
            out[f'ko_peak_r2_{tag}'] = arms[a]['ko_peaks']['r2']
            out[f'log2fc_pearson_{tag}'] = arms[a]['log2fc']['pearson']
            out[f'lost_auc_{tag}'] = arms[a]['lost_roc']['auc']
            out[f'gained_auc_{tag}'] = arms[a]['gained_roc']['auc']
    for s in ('16', '64', '256', '1024'):
        if s in ms:
            out[f'wt_near_peaks_r_{s}bp'] = ms[s]['near_peaks']
    # Summit/shape/width over strong WT peaks (top half by WT peak strength).
    out.update({'strong_peaks_clipped_frac': st.exp_clipped.mean(),
                'summit_abs_offset_median_bp': po.median(), 'summit_within_64bp': (po <= 64).mean(),
                'ctcf_summit_abs_offset_median_bp': co.median(), 'ctcf_summit_within_64bp': (co <= 64).mean(),
                'peak_shape_r': st.shape_r.median(),
                'fwhm_pred_bp': st.pred_fwhm_bp.median(), 'fwhm_exp_bp': st.exp_fwhm_bp.median()})
    return out


def despine(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def plot_resolution(runs, path):
    fb = runs[0]['m']['fine_scale']['fine_bin_bp']
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.4))

    ax = axes[0]
    for r, c in zip(runs, PALETTE):
        ms = r['m']['fine_scale']['multiscale_pearson_log1p']
        s = sorted(int(k) for k in ms)
        ax.plot(s, [ms[str(k)]['near_peaks'] for k in s], 'o-', color=c, label=r['label'], ms=4)
    ax.set_xscale('log', base=2)
    ax.set_xlabel('Scale scored (bp)')
    ax.set_ylabel('WT Pearson (log1p), bins within 2 kb of peaks')
    ax.set_title('(a) Correlation vs scale', fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    despine(ax)

    ax = axes[1]
    ceil = runs[0]['m']['fine_scale']['multiscale_pearson_log1p']
    s = sorted(int(k) for k in ceil)
    ax.plot(s, [ceil[str(k)]['ceiling'] for k in s], '--', color='gray',
            label='ceiling: experiment coarsened\nto this resolution')
    for r, c in zip(runs, PALETTE):
        mb = r['m']['model_bin_bp']
        ax.plot([mb], [r['m']['fine_scale']['multiscale_pearson_log1p'][str(fb)]['near_peaks']], 'o', color=c,
                ms=8, label=r['label'])
    ax.set_xscale('log', base=2)
    ax.set_xlabel('Output resolution (bp)')
    ax.set_ylabel(f'WT Pearson at {fb} bp near peaks')
    ax.set_title(f'(b) Score at {fb} bp vs what that\nresolution could reach on this data', fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, loc='lower left')
    despine(ax)

    ax = axes[2]
    xs = np.arange(0, 513, 8)
    for i, (r, c) in enumerate(zip(runs, PALETTE)):
        f = r['fine'][r['fine'].exp_wt >= r['fine'].exp_wt.median()]
        po = f.pred_offset_bp.abs().values
        ax.plot(xs, [(po <= x).mean() for x in xs], color=c, label=r['label'])
        if i == 0:
            co = f.ctcf_offset_bp.abs().values
            ax.plot(xs, [(co <= x).mean() for x in xs], ':', color='gray', lw=2, label='CTCF-input summit')
    ax.set_xlabel('|predicted - experimental summit| (bp)')
    ax.set_ylabel('Fraction of strong WT peaks')
    ax.set_title('(c) Summit placement', fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    despine(ax)

    ax = axes[3]
    base = runs[0]
    keep = (base['fine'].exp_wt >= base['fine'].exp_wt.median()).values
    L = base['prof']['profiles'].shape[-1]
    x = (np.arange(L) - L // 2) * fb
    ax.fill_between(x, 0, base['prof']['profiles'][keep, 0].mean(0), color='#9aa5d9', alpha=0.6,
                    label='experiment', step='mid')
    for r, c in zip(runs, PALETTE):
        k = (r['fine'].exp_wt >= r['fine'].exp_wt.median()).values
        ax.plot(x, r['prof']['profiles'][k, 1].mean(0), color=c, label=r['label'])
    ax.set_xlabel('bp from peak (eval-grid summit)')
    ax.set_ylabel('Mean WT RAD21, strong peaks')
    ax.set_title('(d) Mean peak profile', fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    despine(ax)

    fig.tight_layout()
    fig.savefig(path + '.png', dpi=200)
    fig.savefig(path + '.pdf')
    plt.close(fig)


def plot_peaks(runs, path, n=12, seed=0):
    """Strong WT peaks present in every run: the n/2 strongest and n/2 random."""
    keys = None
    for r in runs:
        k = set(zip(r['fine'].chrom, r['fine'].summit))
        keys = k if keys is None else keys & k
    base = runs[0]['fine']
    common = base[[(c, s) in keys for c, s in zip(base.chrom, base.summit)]]
    strong = common[common.exp_wt >= common.exp_wt.median()]
    top = strong.nlargest(n // 2, 'exp_wt')
    rest = strong.drop(top.index)
    rnd = rest.sample(min(n - len(top), len(rest)), random_state=seed)
    pick = pd.concat([top.assign(how='strongest'), rnd.assign(how='random strong')])
    fb = runs[0]['m']['fine_scale']['fine_bin_bp']
    idx = [{(c, s): i for i, (c, s) in enumerate(zip(r['fine'].chrom, r['fine'].summit))} for r in runs]
    cols = 4
    fig, axes = plt.subplots(int(np.ceil(len(pick) / cols)), cols, figsize=(4.2 * cols, 2.6 * np.ceil(len(pick) / cols)),
                             squeeze=False)
    for ax, (_, p) in zip(axes.flat, pick.iterrows()):
        key = (p.chrom, p.summit)
        prof = runs[0]['prof']['profiles'][idx[0][key]]
        x = (np.arange(prof.shape[-1]) - prof.shape[-1] // 2) * fb
        ax.fill_between(x, 0, prof[0], color='#9aa5d9', alpha=0.6, step='mid', label='experiment')
        ax2 = ax.twinx()
        ax2.plot(x, prof[2], color='#999999', lw=0.8, ls=':', label='CTCF input')
        ax2.set_yticks([])
        for spine in ax2.spines.values():
            spine.set_visible(False)
        for r, i, c in zip(runs, idx, PALETTE):
            ax.plot(x, r['prof']['profiles'][i[key], 1], color=c, lw=1.2, label=r['label'])
        ax.set_title(f'{p.chrom}:{p.summit:,} [{p.how}]', fontsize=8)
        ax.tick_params(labelsize=7)
        despine(ax)
    axes.flat[0].legend(frameon=False, fontsize=7, loc='upper left')
    for ax in list(axes.flat)[len(pick):]:
        ax.axis('off')
    fig.suptitle(f'WT RAD21 at strong peaks, {fb} bp grid (coarser models linearly interpolated); '
                 'dotted = CTCF input (own axis)', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path + '.png', dpi=200)
    fig.savefig(path + '.pdf')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', nargs='+', required=True, help='DIR=LABEL per run.')
    p.add_argument('--out', required=True)
    args = p.parse_args()
    runs = [load(r) for r in args.runs]
    for key in ('chroms', 'bin_bp'):
        vals = {json.dumps(r['m'][key]) for r in runs}
        if len(vals) > 1:
            raise SystemExit(f'Runs differ in {key}: {vals}; they are not scored on one peak set.')
    if len({r['m']['fine_scale']['fine_bin_bp'] for r in runs}) > 1:
        raise SystemExit('Runs differ in --fine-bin-bp.')
    os.makedirs(args.out, exist_ok=True)
    table = pd.DataFrame([row(r) for r in runs])
    table.to_csv(os.path.join(args.out, 'comparison.tsv'), sep='\t', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 50, 'display.precision', 3):
        print(table.set_index('run').T)
    plot_resolution(runs, os.path.join(args.out, 'fig_resolution'))
    plot_peaks(runs, os.path.join(args.out, 'fig_peaks'))
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
