import pickle
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

home = Path.home()
source = home / (
    'knn_fix_runs/ds1_knn_free_gpu_20261123_093107/'
    '20261123_093129_ds1_knn_300/history.pkl'
)

base = Path('results/network/DS1/knn_k5_vectorized_20261123')
out = base / 'figures'
out.mkdir(parents=True, exist_ok=True)

with source.open('rb') as f:
    h = sorted(pickle.load(f), key=lambda r: int(r['epoch']))

e = [int(r['epoch']) for r in h]

assert e == list(range(300)), 'History is not complete'
assert list(h[-1]['hist_R']) == [831, 183, 10], 'Wrong run'
assert abs(float(h[-1]['mll']) + 7154.572265625) < .02
assert abs(float(h[-1]['pearsonr']) - .7830028558) < .002
assert int(h[-1]['adam_step']) == 60000

keys = {
    'mll': ('MLL (nats)', 'MLL_300ep'),
    'pearsonr': ('Pearson correlation', 'Pearson_300ep'),
    'mean_R': ('Mean reticulation count', 'mean_R_over_epochs_300ep'),
    'log_Z': ('Learned log Z', 'logZ_curve_300ep'),
    'loss_mean': ('Mean TB loss', 'loss_curve_300ep'),
    'sampled_log_score_mean':
        ('Sampled network log score', 'sampled_log_score_300ep')
}

Y = {
    k: np.array([float(r[k]) for r in h])
    for k in keys
}

R = np.array([r['hist_R'] for r in h], dtype=float)
assert R.shape == (300, 3)
assert np.all(R.sum(axis=1) > 0)

made = []

def store(fig, suffix):
    name = 'DS1_KNN_' + suffix + '.png'
    fig.tight_layout()
    fig.savefig(out / name, dpi=190)
    plt.close(fig)
    made.append(name)
    print('CREATED:', name)

def plotline(k, suffix, title, start=0):
    fig, ax = plt.subplots(figsize=(10.5, 4.7))
    ax.plot(e[start:], Y[k][start:], lw=1.5, color='#126E83')
    ax.set(
        title='DS1 KNN (k=5) | ' + title,
        xlabel='Epoch',
        ylabel=keys[k][0],
        xlim=(start, 299)
    )
    if k == 'loss_mean':
        ax.set_yscale('symlog', linthresh=1)
    ax.grid(alpha=.25)
    store(fig, suffix)

# Full 300-epoch curves
for k, (label, suffix) in keys.items():
    plotline(k, suffix, label)

# Last 100 epochs
plotline('mll', 'MLL_last100_epochs',
         'MLL, epochs 200-299', 200)

plotline('pearsonr', 'Pearson_last100_epochs',
         'Pearson, epochs 200-299', 200)

# Reticulation distribution
fig, ax = plt.subplots(figsize=(10.5, 4.7))
P = R / R.sum(axis=1, keepdims=True)

ax.stackplot(
    e, P.T,
    labels=['R=0', 'R=1', 'R=2'],
    colors=['#899DAA', '#0D8194', '#B45D37']
)
ax.set(
    title='DS1 KNN (k=5) | Reticulation distribution',
    xlabel='Epoch',
    ylabel='Share of sampled networks',
    xlim=(0, 299),
    ylim=(0, 1)
)
ax.legend()
ax.grid(alpha=.2)
store(fig, 'R_distribution_300ep')

# Reticulation counts
fig, ax = plt.subplots(figsize=(10.5, 4.7))

for j, color in enumerate(['#899DAA', '#0D8194', '#B45D37']):
    ax.plot(e, R[:, j], label=f'R={j}', lw=1.3, color=color)

ax.set(
    title='DS1 KNN (k=5) | Reticulation counts',
    xlabel='Epoch',
    ylabel='Number of sampled networks',
    xlim=(0, 299)
)
ax.legend()
ax.grid(alpha=.25)
store(fig, 'R_over_epochs_300ep')

# Combined training diagnostics
fig, axes = plt.subplots(3, 1, figsize=(10.5, 9), sharex=True)

for ax, k in zip(axes, ['mll', 'pearsonr', 'mean_R']):
    ax.plot(e, Y[k], lw=1.3, color='#126E83')
    ax.set_ylabel(keys[k][0])
    ax.grid(alpha=.25)

axes[-1].set(xlabel='Epoch', xlim=(0, 299))
fig.suptitle('DS1 KNN (k=5) | Complete 300-epoch diagnostics')
store(fig, 'training_diagnostics_300ep')

# Document provenance and limitations
(base / 'FIGURES_300_EPOCHS.md').write_text(
    '# DS1 KNN k=5: baseline-style figures\n\n'
    'Source: November 23 free-GPU 300-epoch run, history.pkl.\n'
    'Recorded epochs: 0-299.\n'
    'Final R histogram: [831, 183, 10].\n'
    'Final MLL: -7154.572266. Final Pearson: 0.783003.\n'
    'Final optimizer step: 60000.\n\n'
    'Generated figures:\n'
    + ''.join('- `figures/' + n + '`\n' for n in made)
    + '\nNot generated: repeated final MLL estimates '
      '(independent evaluations needed), and network drawings '
      '(sampled network structures needed).\n'
    'This is not a controlled isolated KNN ablation.\n',
    encoding='utf8'
)

print('DONE:', len(made), 'figures')
