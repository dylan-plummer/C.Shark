"""Line up several benchmark_layer2.py runs (e.g. the Poisson ablation).

    python -m cshark.inference.compare_layer2_benchmarks \\
        --runs benchmarks/layer2_foundation/mse_s2077 benchmarks/layer2_foundation/poisson_s2077 ... \\
        --group-by target_loss --out benchmarks/layer2_foundation/compare_loss

Every run must have been benchmarked on the same data and chromosomes; the
first run is the reference (its loci and its baselines are drawn).  Outputs:

  comparison.tsv      cell x metric, one column per run (+ baselines), --chrom
  summary_by_role.tsv run x role (train / heldout / unseen) x metric means
  summary_by_group.tsv  with --group-by META_KEY (target_loss, seed, ...):
                      group mean and min/max over its runs (seeds) per role
  fig_compare.png     headline metrics per cell, one bar per run, baselines as
                      ticks
  fig_delta.png       each run minus the reference, per cell -- small
                      differences between runs are easier to read here
  fig_groups.png      with --group-by: group mean per role, runs as dots
  fig_loci_*.png      the reference run's loci, every run's prediction overlaid
"""
import os
import json
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from cshark.inference.benchmark_layer2 import (SPLITS, RUN_COLORS, GRAY, INK, MUTED, MODEL_STYLE, despine, split_bands,
                                               plot_locus, metric_ylim)

HEADLINE = [('pearson_1000bp', 'track Pearson (1 kb)'), ('peak_spearman', 'peak strength Spearman'),
            ('peak_auprc', 'peak present vs absent (AUPRC)'), ('diff_pearson', 'cell-vs-cell log2FC Pearson'),
            ('diff_auroc', 'differential direction (AUROC)'), ('mse_log1p', 'MSE log1p (lower is better)'),
            ('peak_sum_ratio', 'peak signal pred/measured (1 = calibrated)'),
            ('bg_ratio', 'background pred/measured (1 = calibrated)')]
UNBOUNDED = {'mse_log1p', 'peak_sum_ratio', 'peak_height_ratio', 'bg_ratio'}      # not on a 0-1 scale
TARGET_ONE = {'peak_sum_ratio', 'peak_height_ratio', 'bg_ratio'}


def load(run):
    with open(os.path.join(run, 'meta.json')) as fh:
        meta = json.load(fh)
    df = pd.read_csv(os.path.join(run, 'metrics.tsv'), sep='\t')
    return meta, df


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--labels', nargs='+', default=None)
    p.add_argument('--out', required=True)
    p.add_argument('--chrom', default=None, help='Default: the reference run\'s primary chromosome (chr15).')
    p.add_argument('--group-by', default=None, help='meta.json key to group runs by, e.g. target_loss.')
    p.add_argument('--no-loci', action='store_true')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    metas, dfs = zip(*[load(r) for r in args.runs])
    labels = args.labels or [m['label'] for m in metas]
    if len(set(labels)) < len(labels):
        labels = [f'{l} [{i}]' for i, l in enumerate(labels)]
    ref = metas[0]
    chrom = args.chrom or ref['primary_chrom']
    roles = ref['roles']
    cells = sorted(roles, key=lambda c: (SPLITS.index(roles[c]), c))
    for l, m in zip(labels, metas):
        diff = {c for c in cells if m['roles'].get(c) != roles[c]}
        if diff:
            print(f'[compare] WARNING: {l} assigns different roles to {sorted(diff)}: {m["roles"]} '
                  f'(rows use the reference roles)')
        if chrom not in m['chroms']:
            raise SystemExit(f'{l} was not benchmarked on {chrom}')
    if len(labels) > len(RUN_COLORS):
        print(f'[compare] {len(labels)} runs > {len(RUN_COLORS)} colours: group them with --group-by instead.')

    all_df = pd.concat([d.assign(run=l) for d, l in zip(dfs, labels)], ignore_index=True)
    d = all_df[all_df.chrom == chrom]
    model = d[d.model == 'model']
    base = d[(d.model != 'model') & (d.run == labels[0])]

    # tables -----------------------------------------------------------------
    wide = model.pivot_table(index=['cell', 'metric'], columns='run', values='value')[labels]
    for b in ('train_mean', 'ctcf'):
        wide[f'baseline:{b}'] = base[base.model == b].set_index(['cell', 'metric']).value
    wide = wide.reset_index()
    wide.insert(1, 'role', wide.cell.map(roles))
    wide.to_csv(os.path.join(args.out, 'comparison.tsv'), sep='\t', index=False)
    model = model.assign(role=model.cell.map(roles))
    by_role = (model.groupby(['run', 'role', 'metric']).value.mean().unstack('metric')
               .reindex(columns=[m for m, _ in HEADLINE]))
    by_role.to_csv(os.path.join(args.out, 'summary_by_role.tsv'), sep='\t')

    groups = None
    if args.group_by:
        groups = {l: str(m.get(args.group_by)) for l, m in zip(labels, metas)}
        g = model.assign(group=model.run.map(groups))
        per_run = g.groupby(['group', 'run', 'role', 'metric']).value.mean().reset_index()
        agg = per_run.groupby(['group', 'role', 'metric']).value.agg(['mean', 'min', 'max', 'count']).reset_index()
        agg.to_csv(os.path.join(args.out, 'summary_by_group.tsv'), sep='\t', index=False)

    with pd.option_context('display.width', 220, 'display.precision', 3):
        print(by_role)

    # fig_compare ------------------------------------------------------------
    x = np.arange(len(cells))
    off = (np.arange(len(labels)) - (len(labels) - 1) / 2) * min(0.14, 0.7 / max(1, len(labels)))
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.8))
    for ax, (m, title) in zip(axes.flat, HEADLINE):
        split_bands(ax, cells, roles)
        allv = []
        for b, mk in (('train_mean', 's'), ('ctcf', 'D')):
            col, lab = MODEL_STYLE[b]['color'], MODEL_STYLE[b]['label']
            v = [base[(base.model == b) & (base.cell == c) & (base.metric == m)].value.mean() for c in cells]
            if np.isfinite(v).any():
                allv += v
                ax.scatter(x, v, marker=mk, s=24, color=col, label=lab, zorder=3, edgecolors='white',
                           linewidths=0.8)
        for k, l in enumerate(labels):
            v = [model[(model.run == l) & (model.cell == c) & (model.metric == m)].value.mean() for c in cells]
            allv += v
            ax.scatter(x + off[k], v, marker='o', s=40, color=RUN_COLORS[k % len(RUN_COLORS)], label=l, zorder=4,
                       edgecolors='white', linewidths=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(cells, rotation=40, ha='right', fontsize=7)
        ax.set_xlim(-0.6, len(cells) - 0.4)
        if m in TARGET_ONE:
            ax.axhline(1, color=GRAY, lw=0.8, ls=':')
            allv += [1.0]
        metric_ylim(ax, allv, top=None if m in UNBOUNDED else 1.0)
        ax.set_title(title, fontsize=9, color=INK, pad=14)
        despine(ax)
    h, l_ = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l_, fontsize=7, frameon=False, loc='lower center', ncol=min(len(l_), 5))
    fig.suptitle(f'Layer-2 RAD21 runs on {chrom} (never trained on)', fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(os.path.join(args.out, 'fig_compare.png'), dpi=180)
    plt.close(fig)

    # fig_delta ----------------------------------------------------------------
    if len(labels) > 1:
        fig, axes = plt.subplots(2, 4, figsize=(16, 6.2))
        for ax, (m, title) in zip(axes.flat, HEADLINE):
            split_bands(ax, cells, roles)
            r = model[(model.run == labels[0]) & (model.metric == m)].set_index('cell').value
            for k, l in enumerate(labels[1:], start=1):
                v = model[(model.run == l) & (model.metric == m)].set_index('cell').value
                dv = [(v.get(c, np.nan) - r.get(c, np.nan)) for c in cells]
                ax.plot(x, dv, marker='o', ms=5, lw=0, color=RUN_COLORS[k % len(RUN_COLORS)], label=l, zorder=3)
            ax.axhline(0, color=GRAY, lw=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels(cells, rotation=40, ha='right', fontsize=7)
            ax.set_title(f'{title}\n(run - {labels[0]})', fontsize=8.5, color=INK, pad=14)
            despine(ax)
        h, l_ = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, l_, fontsize=7, frameon=False, loc='lower center', ncol=min(len(l_), 4))
        fig.suptitle(f'Difference from {labels[0]} on {chrom}', fontsize=11, color=INK)
        fig.tight_layout(rect=(0, 0.06, 1, 0.95))
        fig.savefig(os.path.join(args.out, 'fig_delta.png'), dpi=180)
        plt.close(fig)

    # fig_groups -------------------------------------------------------------
    if groups:
        gnames = list(dict.fromkeys(groups[l] for l in labels))
        rl = [r for r in SPLITS if r in set(roles.values())]
        fig, axes = plt.subplots(2, 4, figsize=(15, 6.2))
        for ax, (m, title) in zip(axes.flat, HEADLINE):
            for gi, gname in enumerate(gnames):
                pts = per_run[(per_run.group == gname) & (per_run.metric == m)]
                xs = np.arange(len(rl)) + (gi - (len(gnames) - 1) / 2) * 0.25
                means = [pts[pts.role == r].value.mean() for r in rl]
                ax.scatter(xs, means, marker='_', s=420, linewidths=2.4, color=RUN_COLORS[gi % len(RUN_COLORS)],
                           label=f'{args.group_by}={gname} (mean)', zorder=3)
                for xi, r in zip(xs, rl):
                    vals = pts[pts.role == r].value.values
                    ax.scatter(np.full(len(vals), xi), vals, s=18, color=RUN_COLORS[gi % len(RUN_COLORS)],
                               edgecolors='white', linewidths=0.6, zorder=4)
            ax.set_xticks(np.arange(len(rl)))
            ax.set_xticklabels([f'{r} cells' for r in rl], fontsize=8)
            if m in TARGET_ONE:
                ax.axhline(1, color=GRAY, lw=0.8, ls=':')
            metric_ylim(ax, list(per_run[per_run.metric == m].value.values) + ([1.0] if m in TARGET_ONE else []),
                        top=None if m in UNBOUNDED else 1.0)
            ax.set_xlim(-0.6, len(rl) - 0.4)
            ax.set_title(title, fontsize=9, color=INK)
            despine(ax)
        h, l_ = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, l_, fontsize=8, frameon=False, loc='lower center', ncol=len(gnames))
        fig.suptitle(f'Runs grouped by {args.group_by} on {chrom} (dots = individual runs, e.g. seeds)',
                     fontsize=11, color=INK)
        fig.tight_layout(rect=(0, 0.06, 1, 0.95))
        fig.savefig(os.path.join(args.out, 'fig_groups.png'), dpi=180)
        plt.close(fig)

    # loci -------------------------------------------------------------------
    if not args.no_loci:
        loci = pd.read_csv(os.path.join(args.runs[0], 'loci.tsv'), sep='\t')
        run_preds = {}
        for run, l in zip(args.runs, labels):
            run_preds[l] = {}
            for c in cells:
                z = np.load(os.path.join(run, 'preds', f'{c}_{chrom}.npz'))
                run_preds[l][c] = {'pred': z['pred'].astype(np.float32), 'meas': z['meas'].astype(np.float32),
                                   'bin_bp': int(z['bin_bp'])}
        tracks = run_preds[labels[0]]
        for i, lc in enumerate(loci.itertuples(index=False)):
            plot_locus((lc.chrom, int(lc.start), int(lc.end)), tracks, cells, roles,
                       os.path.join(args.out, f'fig_loci_{i}_{lc.chrom}_{lc.start}.png'), run_preds=run_preds)
    print(f'[compare] -> {args.out}')


if __name__ == '__main__':
    main()
