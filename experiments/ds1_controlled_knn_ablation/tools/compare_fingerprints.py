#!/usr/bin/env python
"""Compare reference vs optimised fingerprints; print max abs / rel differences for every quantity.

  python compare_fingerprints.py REF.pt OPT.pt [--rtol 1e-12] [--grad-rtol 1e-10] [--require R0,R1,R2,case0,...]

Tolerances (CPU, float64 features, same op order): the optimised code is expected to be BITWISE identical; the defaults
allow 1e-12 relative on per-trajectory quantities (float64 re-association of a 5-term sum) and 1e-10 on the
gradient / parameter-change norm ratio (float32 network).  Discrete actions, R, step masks, merge-case histograms and
action-type histograms must be EXACTLY equal.  Exit 0 only if everything passes and every --require item is covered.
Coverage keys: R0 R1 R2 case0 case1 case2 case3 ret stop empty_cand lambda_var replay
"""
import argparse
import sys
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument('ref'); ap.add_argument('opt')
ap.add_argument('--rtol', type=float, default=1e-12)
ap.add_argument('--grad-rtol', type=float, default=1e-10)
ap.add_argument('--require', default='')
a = ap.parse_args()
A, B = torch.load(a.ref, weights_only=False), torch.load(a.opt, weights_only=False)
ok = True
fails = []


def check(cond, msg):
    global ok
    if not cond:
        ok = False
        fails.append(msg)


def diff(x, y):
    x, y = torch.as_tensor(x).double().flatten(), torch.as_tensor(y).double().flatten()
    if x.shape != y.shape:
        return float('inf'), float('inf'), False
    fx, fy = torch.isfinite(x), torch.isfinite(y)
    pattern = bool(torch.equal(fx, fy)) and bool(torch.equal(x[~fx].nan_to_num(0), y[~fy].nan_to_num(0)))
    f = fx & fy
    d = (x[f] - y[f]).abs()
    r = d / y[f].abs().clamp_min(1e-300)
    return (float(d.max()) if d.numel() else 0.0), (float(r.max()) if r.numel() else 0.0), pattern


print('model hash  ref %s  opt %s' % (A['model_sha256'][:16], B['model_sha256'][:16]))
check(A['model_sha256'] == B['model_sha256'], 'model weights differ')
check((A.get('ckpt') or {}).get('sha256') == (B.get('ckpt') or {}).get('sha256'), 'different checkpoints')
check(len(A['batches']) == len(B['batches']), 'different batch counts')
cov = {k: 0 for k in ('R0', 'R1', 'R2', 'case0', 'case1', 'case2', 'case3', 'ret', 'stop', 'empty_cand', 'lambda_var', 'replay')}
lam_vals = set()
for bi, (x, y) in enumerate(zip(A['batches'], B['batches'])):
    print('\n== batch %d (%d trajectories)' % (bi, len(x['actions'])))
    dx = [[d for d, _ in t] for t in x['actions']]
    dy = [[d for d, _ in t] for t in y['actions']]
    check(dx == dy, 'batch %d: discrete actions differ' % bi)
    cx = [v for t in x['actions'] for _, c in t for v in c]
    cy = [v for t in y['actions'] for _, c in t for v in c]
    m = diff(cx, cy) if len(cx) == len(cy) else (float('inf'),) * 2 + (False,)
    print('  discrete actions identical: %s | continuous actions max abs %.3e max rel %.3e' % (dx == dy, m[0], m[1]))
    check(m[1] <= a.rtol and m[2], 'batch %d: continuous actions' % bi)
    print('  action types %s | %s' % (x['action_types'], 'identical' if x['action_types'] == y['action_types'] else 'DIFFER'))
    check(x['action_types'] == y['action_types'], 'batch %d: action-type histogram' % bi)
    print('  merge cases %s | %s' % (x['merge_cases'], 'identical' if x['merge_cases'] == y['merge_cases'] else 'DIFFER %s' % y['merge_cases']))
    check(x['merge_cases'] == y['merge_cases'], 'batch %d: merge-case histogram' % bi)
    sm = x['step_masks'] == y['step_masks']
    print('  per-step masks/candidates (%d steps, keys %s): %s' % (len(x['step_masks']),
          sorted({k for s in x['step_masks'] for k in s}), 'identical' if sm else 'DIFFER'))
    check(sm, 'batch %d: step masks / candidate masks differ' % bi)
    for key in sorted(set(x['tensors']) | set(y['tensors'])):
        if key not in x['tensors'] or key not in y['tensors']:
            check(False, 'batch %d: tensor %s missing on one side' % (bi, key)); continue
        d = diff(x['tensors'][key], y['tensors'][key])
        print('  %-16s max abs %.3e  max rel %.3e  non-finite pattern equal %s' % (key, *d))
        check(d[1] <= a.rtol and d[2], 'batch %d: %s' % (bi, key))
    d = diff([x['loss']], [y['loss']])
    print('  loss            ref %.10g  rel diff %.3e' % (x['loss'], d[1]))
    check(d[1] <= a.rtol * 1e3 and d[2], 'batch %d: loss' % bi)
    for key in ('grad', 'param_delta'):
        gx, gy = x.get(key), y.get(key)
        if gx is None and gy is None:
            continue
        if gx is None or gy is None or gx.shape != gy.shape:
            check(False, 'batch %d: %s missing/shape' % (bi, key)); continue
        n = float(gx.norm())
        dn = float((gx - gy).norm())
        md = float((gx - gy).abs().max())
        print('  %-14s %d entries  max abs %.3e  ||d||/||ref|| %.3e  finite %s/%s' % (
            key, gx.numel(), md, dn / max(n, 1e-300), bool(torch.isfinite(gx).all()), bool(torch.isfinite(gy).all())))
        check(dn / max(n, 1e-300) <= a.grad_rtol and bool(torch.isfinite(gx).all()) == bool(torch.isfinite(gy).all()),
              'batch %d: %s' % (bi, key))
    gx, gy = x['gauss'], y['gauss']
    gd = {k: diff([gx[k]], [gy[k]])[1] for k in gx}
    print('  gaussian params n=%d nonfinite %d/%d  max rel diff over (loc_sum, scale_sum, scale_max, scale_min) %.3e' % (
        gx['n'], gx['nonfinite'], gy['nonfinite'], max(gd.values())))
    check(gx['n'] == gy['n'] and gx['nonfinite'] == gy['nonfinite'] and max(gd.values()) <= a.rtol * 1e3, 'batch %d: gaussian' % bi)
    check(x['lambda_states'] == y['lambda_states'], 'batch %d: lambda values differ' % bi)
    if y.get('fast_stats'):
        fs = y['fast_stats']
        print('  fast_features: hits merge %s ret %s, misses %s, verify max rel %s' % (
            fs.get('hit_merge'), fs.get('hit_ret'), fs.get('miss'), fs.get('verify_max_rel')))
    # coverage (reference side)
    nret = x['tensors'].get('n_ret')
    if nret is not None:
        for r in (0, 1, 2):
            cov['R%d' % r] += int((nret == r).sum())
    for c in range(4):
        cov['case%d' % c] += x['merge_cases'][c]
    for ty, n in x['action_types'].items():
        if ty == 'ret':
            cov['ret'] += n
        elif ty != 'merge':
            cov['stop'] += n
    cov['empty_cand'] += sum(s.get('_empty_candidate_rows', 0) for s in x['step_masks'])
    for s in x['lambda_states']:
        lam_vals.add(s)
    cov['replay'] += 1 if len(x['actions']) > 0 else 0
cov['lambda_var'] = max(0, len(lam_vals) - 1)
print('\ncoverage (reference run):', cov)
for k in [r for r in a.require.split(',') if r]:
    check(cov.get(k, 0) > 0, 'required coverage missing: %s' % k)
print('\nFAILURES:\n  ' + '\n  '.join(fails) if fails else '\nno failures')
print('EQUIVALENT' if ok else 'NOT EQUIVALENT')
sys.exit(0 if ok else 1)
