#!/usr/bin/env python
"""Figures from the two controlled runs ONLY (no historical run is drawn: the comparison is not mixed with history).

  python tools/make_figures.py --runs <runs/seed_1> --out <figures>

Per run (figures/<arm>/NN_*.png) and comparison overlays (figures/comparison/NN_*.png). Missing / partial runs are drawn
as far as their history goes, and the title says how many epochs exist (no figure ever claims more than was run).
"""
import argparse, json, os, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument('--runs', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args()
ARMS = {'off': ('KNN disabled', '#257de0'), 'on': ('KNN k=5', '#f47230')}     # validated categorical slots 1, 2
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6',
                     'grid.linewidth': 0.6, 'axes.edgecolor': '#999999', 'axes.labelcolor': '#191919',
                     'xtick.color': '#666666', 'ytick.color': '#666666', 'font.size': 10, 'lines.linewidth': 2,
                     'figure.dpi': 130, 'legend.frameon': False, 'axes.axisbelow': True})

H = {}
for arm in ARMS:
    p = os.path.join(a.runs, 'knn_' + arm, 'history.pkl')
    if os.path.exists(p):
        H[arm] = pickle.load(open(p, 'rb'))
if not H:
    raise SystemExit('no history.pkl under ' + a.runs)


def series(h, key):
    x = np.array([r['epoch'] for r in h], float)
    y = np.array([np.nan if r.get(key) is None else float(r[key]) for r in h], float)
    return x, y


# (file name, key, y label, log-scale?)
PANELS = [
    ('01_tb_loss_mean', 'loss_mean', 'TB loss, epoch mean', True),
    ('02_tb_loss_max', 'loss_max', 'TB loss, epoch max', True),
    ('03_log_Z', 'log_Z', 'log Z', False),
    ('04_mll', 'mll', 'MLL (1024 trajectories)', False),
    ('05_pearsonr_common', 'pearsonr_common', 'Pearson r, log P vs log R (fixed common set)', False),
    ('06_pearsonr_own', 'pearsonr', 'Pearson r (run-specific state set)', False),
    ('07_mean_R', 'mean_R', 'mean reticulations, sampled', False),
    ('08_sampled_log_score', 'sampled_log_score_mean', 'mean log score of training samples', False),
    ('09_edge_at_bound', 'edge_at_bound_frac', 'branch lengths at the clip bound (fraction)', False),
    ('10_edge_scale_max', 'edge_scale_max', 'largest Gaussian scale, edge head', True),
    ('11_lr', 'lr', 'learning rate (model)', True),
    ('12_epoch_wall', 'epoch_wall_s', 'epoch wall time (s)', False),
]


def lr_first(h):
    for r in h:
        if isinstance(r.get('lr'), (list, tuple)):
            r['lr'] = r['lr'][0]


for h in H.values():
    lr_first(h)


def draw(ax, arm, key, logy):
    x, y = series(H[arm], key)
    if logy:
        y = np.where(y > 0, y, np.nan)
    ax.plot(x, y, color=ARMS[arm][1], label=ARMS[arm][0])
    if np.isfinite(y).any():
        i = np.where(np.isfinite(y))[0][-1]
        ax.annotate(ARMS[arm][0], (x[i], y[i]), xytext=(4, 0), textcoords='offset points', color='#191919', fontsize=8, va='center')


def finish(fig, ax, ylabel, logy, title, path, xlabel='epoch'):
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale('log')
    ax.set_title(title, loc='left', fontsize=10, color='#191919')
    fig.tight_layout(); os.makedirs(os.path.dirname(path), exist_ok=True); fig.savefig(path); plt.close(fig)


for arm, h in H.items():
    for name, key, yl, logy in PANELS:
        fig, ax = plt.subplots(figsize=(6.4, 3.6)); draw(ax, arm, key, logy)
        finish(fig, ax, yl, logy, f'{ARMS[arm][0]}: {yl}  ({len(h)} epochs)', os.path.join(a.out, 'knn_' + arm, name + '.png'))
    # reticulation histogram of evaluation samples (stacked area of hist_R fractions)
    hr = [r.get('hist_R') for r in h]
    if any(v is not None for v in hr):
        m = max(len(v) for v in hr if v is not None)
        M = np.array([(np.pad(np.asarray(v, float), (0, m - len(v))) / max(sum(v), 1)) if v is not None else np.full(m, np.nan) for v in hr])
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        blues = ['#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e', '#0a2c5c']
        ax.stackplot([r['epoch'] for r in h], M.T, colors=blues[:m], labels=[f'R={k}' for k in range(m)], edgecolor='white', linewidth=0.5)
        ax.set_ylim(0, 1); ax.legend(loc='upper left', ncol=m, fontsize=8)
        finish(fig, ax, 'fraction of evaluation samples', False, f'{ARMS[arm][0]}: reticulation count distribution',
               os.path.join(a.out, 'knn_' + arm, '13_hist_R.png'))

if len(H) == 2:
    n = {k: len(v) for k, v in H.items()}
    for name, key, yl, logy in PANELS:
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        for arm in ARMS:
            draw(ax, arm, key, logy)
        ax.legend(loc='best', fontsize=8)
        finish(fig, ax, yl, logy, f'{yl}  (off {n["off"]} / on {n["on"]} epochs)', os.path.join(a.out, 'comparison', name + '.png'))
    # final MLL repeats (strip + mean)
    fin = {}
    for arm in ARMS:
        p = os.path.join(a.runs, 'knn_' + arm, 'final_mlls.p')
        if os.path.exists(p):
            fin[arm] = np.asarray(pickle.load(open(p, 'rb')), float)
    if len(fin) == 2:
        fig, ax = plt.subplots(figsize=(4.8, 3.6))
        for i, arm in enumerate(ARMS):
            v = fin[arm]; jit = (np.arange(len(v)) - (len(v) - 1) / 2) * 0.03
            ax.scatter(i + jit, v, s=40, color=ARMS[arm][1], edgecolor='white', linewidth=1.5, zorder=3, label=ARMS[arm][0])
            ax.hlines(v.mean(), i - 0.25, i + 0.25, color='#191919', linewidth=2)
            ax.annotate(f'{v.mean():.2f} ± {v.std(ddof=1):.2f}', (i + 0.27, v.mean()), fontsize=8, va='center')
        ax.set_xticks([0, 1]); ax.set_xticklabels([ARMS[k][0] for k in ARMS]); ax.set_xlim(-0.6, 1.9); ax.legend(fontsize=8)
        finish(fig, ax, 'final MLL', False, f'Final MLL, {len(fin["off"])} seeded repeats (single training seed)',
               os.path.join(a.out, 'comparison', '13_final_mll_repeats.png'), xlabel='')
print('figures written to', a.out)
