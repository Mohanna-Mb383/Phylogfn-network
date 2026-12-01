#!/usr/bin/env python
"""Reproducibility + results report for the controlled DS1 KNN ablation (machine-readable JSON + Markdown).

  python tools/make_report.py --abl <bundle root> --runs <runs/seed_1> --out <reports/ablation_report>

Only numbers read from the two run directories are reported. The status says COMPLETE only when both arms have
DONE.json, 300 epochs of history and 300 checkpoints; otherwise the report is labelled PARTIAL with each arm's progress.
"""
import argparse, json, os, pickle, glob, hashlib
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--abl', required=True); ap.add_argument('--runs', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--epochs', type=int, default=300)
a = ap.parse_args()
ARMS = ('off', 'on')


def sha(p):
    h = hashlib.sha256(); h.update(open(p, 'rb').read()); return h.hexdigest()


def load_yaml_flat(p):
    import yaml
    out = {}

    def rec(d, pre=''):
        for k, v in d.items():
            if isinstance(v, dict):
                rec(v, pre + k + '.')
            else:
                out[pre + k] = v
    rec(yaml.safe_load(open(p)))
    return out


R = {'arms': {}}
for arm in ARMS:
    d = os.path.join(a.runs, 'knn_' + arm)
    r = {'dir': d, 'exists': os.path.isdir(d)}
    if r['exists']:
        h = pickle.load(open(os.path.join(d, 'history.pkl'), 'rb')) if os.path.exists(os.path.join(d, 'history.pkl')) else []
        r['epochs_completed'] = len(h)
        r['checkpoints'] = len(glob.glob(os.path.join(d, 'checkpoints', 'checkpoint_*.pt')))
        r['done'] = os.path.exists(os.path.join(d, 'DONE.json'))
        r['meta'] = json.load(open(os.path.join(d, 'run_meta.json'))) if os.path.exists(os.path.join(d, 'run_meta.json')) else {}
        r['config_yaml_sha256'] = sha(os.path.join(d, 'config.yaml')) if os.path.exists(os.path.join(d, 'config.yaml')) else None
        if h:
            def col(k):
                return np.array([np.nan if x.get(k) is None else float(x[k] if not isinstance(x[k], (list, tuple)) else x[k][0]) for x in h])
            last10 = slice(max(len(h) - 10, 0), len(h))
            loss = col('loss_mean'); ls = col('sampled_log_score_mean'); mll = col('mll')
            r['last_epoch'] = {k: (None if np.isnan(col(k)[-1]) else float(col(k)[-1])) for k in
                               ('temperature', 'loss_mean', 'log_Z', 'mll', 'pearsonr_common', 'pearsonr', 'mean_R',
                                'sampled_log_score_mean', 'edge_at_bound_frac', 'edge_scale_max')}
            r['last10_mean'] = {k: float(np.nanmean(col(k)[last10])) for k in
                                ('loss_mean', 'mll', 'pearsonr_common', 'mean_R', 'sampled_log_score_mean')}
            r['best_mll'] = {'value': float(np.nanmax(mll)), 'epoch': int(h[int(np.nanargmax(mll))]['epoch'])} if np.isfinite(mll).any() else None
            r['rejected_updates'] = int(sum(x['n_updates_rejected'] for x in h))
            r['accepted_updates'] = int(sum(x['n_updates_accepted'] for x in h))
            bad = [int(x['epoch']) for x, l, s in zip(h, loss, ls) if (l > 1e6) or (s < -1e4)]
            r['divergence'] = {'epochs_with_loss_gt_1e6_or_mean_log_score_lt_-1e4': bad[:50], 'count': len(bad),
                               'first': bad[0] if bad else None,
                               'max_loss_mean': float(np.nanmax(loss)), 'max_loss_epoch': int(h[int(np.nanargmax(loss))]['epoch'])}
            r['wall'] = {'total_h': float(np.nansum(col('epoch_wall_s')) / 3600), 'median_epoch_min': float(np.nanmedian(col('epoch_wall_s')) / 60),
                         'peak_gpu_MB': float(np.nanmax(col('peak_gpu_MB'))) if np.isfinite(col('peak_gpu_MB')).any() else None}
        fd = os.path.join(d, 'final_mlls_detail.json')
        if os.path.exists(fd):
            det = json.load(open(fd))
            r['final_mll'] = {'values': [x['mll'] for x in det], 'seeds': [x['seed'] for x in det],
                              'mean': float(np.mean([x['mll'] for x in det])), 'std_ddof1': float(np.std([x['mll'] for x in det], ddof=1)),
                              'mean_R': float(np.mean([x['mean_R'] for x in det]))}
    R['arms'][arm] = r

A = R['arms']
complete = all(A[k].get('done') and A[k].get('epochs_completed') == a.epochs and A[k].get('checkpoints') == a.epochs for k in ARMS)
R['status'] = 'COMPLETE' if complete else 'PARTIAL'

# ---------- identity
idn = {}
if all(A[k].get('meta') for k in ARMS):
    mo, mn = A['off']['meta'], A['on']['meta']
    for k in ('code_sha256', 'dataset_sha256', 'initial_params_sha256', 'seed', 'torch', 'cuda', 'gpu', 'host', 'python', 'numpy',
              'cudnn_deterministic', 'cudnn_benchmark', 'init_state', 'env'):
        idn[k] = {'off': mo.get(k), 'on': mn.get(k), 'identical': (k in mo and k in mn and mo[k] == mn[k]),
                  'missing': not (k in mo and k in mn)}
    idn['resumes'] = {'off': mo.get('resumes', []), 'on': mn.get('resumes', [])}
cfgs = [os.path.join(A[k]['dir'], 'config.yaml') for k in ARMS]
if all(os.path.exists(p) for p in cfgs):
    fo, fn = load_yaml_flat(cfgs[0]), load_yaml_flat(cfgs[1])
    diff = sorted(k for k in set(fo) | set(fn) if fo.get(k) != fn.get(k))
    idn['run_config_differences'] = {k: {'off': fo.get(k), 'on': fn.get(k)} for k in diff}
    RUN_ID_FIELDS = {'OUTPUT_PATH'}                      # set per run by train_net (the run directory)
    idn['run_id_fields_ignored'] = sorted(RUN_ID_FIELDS)
    idn['run_configs_differ_only_in_knn_enabled'] = [k for k in diff if k not in RUN_ID_FIELDS] == ['ENV.NETWORK.KNN.ENABLED']
cc = os.path.join(a.abl, 'reports', 'vm03_config_comparison.json')
if os.path.exists(cc):
    c = json.load(open(cc)); idn['config_proof'] = {'equality_proof_passed': c['equality_proof']['passed'],
                                                    'specification_checks_passed': c['specification_checks']['all_passed']}
R['identity'] = idn

# ---------- paired deltas (on - off); evaluation repeats are paired by evaluation seed
if all('final_mll' in A[k] for k in ARMS):
    fo, fn = A['off']['final_mll'], A['on']['final_mll']
    if fo['seeds'] == fn['seeds']:
        dlt = np.array(fn['values']) - np.array(fo['values'])
        R['paired_final_mll_delta_on_minus_off'] = {
            'per_seed': dlt.tolist(), 'mean': float(dlt.mean()), 'std_ddof1': float(dlt.std(ddof=1)),
            'n_evaluation_repeats': int(len(dlt)), 'all_same_sign': bool((dlt > 0).all() or (dlt < 0).all()),
            'caveat': 'ONE training seed per arm. The repeats only measure the Monte-Carlo noise of the MLL estimator '
                      'for these two trained models; they say nothing about seed-to-seed training variability, so no '
                      'claim about KNN in general follows from this delta.'}
for k in ('last10_mean', 'last_epoch'):
    if all(k in A[x] for x in ARMS):
        R['delta_' + k + '_on_minus_off'] = {m: A['on'][k][m] - A['off'][k][m] for m in A['off'][k]
                                             if A['on'][k][m] is not None and A['off'][k][m] is not None}
gm = os.path.join(a.runs, 'gpu_monitor.csv')
if os.path.exists(gm):
    rows = [l.strip().split(',') for l in open(gm) if l.strip() and not l.startswith('unix_time')]
    R['gpu_contention_samples'] = {'n': len(rows), 'contended': sum(r[1] == 'True' for r in rows)}
    R['timing_caveat'] = ('wall times measured while the GPU was shared with another user are not comparable '
                          'between arms' if R['gpu_contention_samples']['contended'] else 'no contention sampled')

os.makedirs(os.path.dirname(os.path.abspath(a.out)) or '.', exist_ok=True)
json.dump(R, open(a.out + '.json', 'w'), indent=1, default=str)

# ---------- markdown
L = [f'# DS1 controlled KNN ablation — report ({R["status"]}, target {a.epochs} epochs per arm)', '']
if not complete:
    L += ['**Not complete.** Results below are interim and must not be cited as final.', '']
L += ['| | KNN disabled | KNN k=5 |', '|---|---|---|']


def g(arm, *ks, fmt='{:.3f}'):
    v = A[arm]
    for k in ks:
        v = v.get(k) if isinstance(v, dict) else None
    return '—' if v is None else (fmt.format(v) if isinstance(v, (int, float)) else str(v))


rows = [('epochs completed', ('epochs_completed',), '{}'), ('checkpoints', ('checkpoints',), '{}'),
        ('final MLL mean', ('final_mll', 'mean'), '{:.3f}'), ('final MLL sd (repeats)', ('final_mll', 'std_ddof1'), '{:.3f}'),
        ('best per-epoch MLL', ('best_mll', 'value'), '{:.3f}'), ('epoch of best MLL', ('best_mll', 'epoch'), '{}'),
        ('MLL, last 10 epochs', ('last10_mean', 'mll'), '{:.3f}'), ('Pearson r (common set), last 10', ('last10_mean', 'pearsonr_common'), '{:.4f}'),
        ('mean R, last 10', ('last10_mean', 'mean_R'), '{:.3f}'), ('TB loss, last 10', ('last10_mean', 'loss_mean'), '{:.4g}'),
        ('log Z, last epoch', ('last_epoch', 'log_Z'), '{:.2f}'), ('divergent epochs', ('divergence', 'count'), '{}'),
        ('first divergent epoch', ('divergence', 'first'), '{}'), ('rejected updates', ('rejected_updates',), '{}'),
        ('total wall (h)', ('wall', 'total_h'), '{:.2f}'), ('peak GPU MB', ('wall', 'peak_gpu_MB'), '{:.0f}')]
for name, ks, fmt in rows:
    L.append(f'| {name} | {g("off", *ks, fmt=fmt)} | {g("on", *ks, fmt=fmt)} |')
if 'paired_final_mll_delta_on_minus_off' in R:
    p = R['paired_final_mll_delta_on_minus_off']
    L += ['', f'**Paired final-MLL delta (on − off):** {p["mean"]:.3f} ± {p["std_ddof1"]:.3f} over {p["n_evaluation_repeats"]} '
          f'evaluation seeds (same sign in all: {p["all_same_sign"]}).', '', '> ' + p['caveat']]
L += ['', '## Identity of the two arms', '']
for k, v in idn.items():
    if isinstance(v, dict) and 'identical' in v:
        L.append(f'- {k}: ' + ('NOT RECORDED' if v['missing'] else 'identical' if v['identical'] else f'DIFFERENT: {v["off"]} vs {v["on"]}'))
if 'run_configs_differ_only_in_knn_enabled' in idn:
    L.append(f'- resolved run configs differ only in ENV.NETWORK.KNN.ENABLED: {idn["run_configs_differ_only_in_knn_enabled"]}')
if 'config_proof' in idn:
    L.append(f'- config proof (tools/make_configs.py): {idn["config_proof"]}')
if 'timing_caveat' in R:
    L += ['', f'Timing: {R["timing_caveat"]} ({R["gpu_contention_samples"]}).']
open(a.out + '.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
