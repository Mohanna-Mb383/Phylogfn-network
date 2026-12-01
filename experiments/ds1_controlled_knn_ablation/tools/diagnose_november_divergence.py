#!/usr/bin/env python
"""Read-only probe of the NOVEMBER DS1 KNN checkpoints around the late divergence (epochs ~195-230).

For each checkpoint: log Z, largest raw log-scale outputs reachable by the heads, the fraction of sampled branch lengths
at the clip-to-box bound, the largest sampled Gaussian scale, and the log score / log R / TB residual of policy samples.
It tests the hypothesis "a Gaussian scale saturates at the e^LOG_SCALE_MAX cap together with clip-to-box atoms" that
was formed from the November history only.

The checkpoints are only READ (torch.load into memory); nothing in the November run directory is written.

  python tools/diagnose_november_divergence.py --source <canonical source> --cfg <November config.yaml> \
     --seqs <DS1.pickle> --ckpt-dir <November run>/checkpoints --epochs 195-235 --n 256 --out reports/november_divergence.json
"""
import argparse, json, os, sys
import numpy as np

ap = argparse.ArgumentParser()
for k in ('--source', '--cfg', '--seqs', '--ckpt-dir', '--out'):
    ap.add_argument(k, required=True)
ap.add_argument('--epochs', default='195-235'); ap.add_argument('--n', type=int, default=256)
ap.add_argument('--chunk', type=int, default=64); ap.add_argument('--device', default='cuda'); ap.add_argument('--seed', type=int, default=1)
a = ap.parse_args()
for k in ('source', 'cfg', 'seqs', 'ckpt_dir', 'out'):
    setattr(a, k, os.path.abspath(getattr(a, k)))
sys.path.insert(0, a.source); os.chdir(a.source)
import torch                                                                  # noqa: E402
from src.configs.defaults import get_cfg_defaults                             # noqa: E402
from src.utils.utils import load_sequences, correct_cfg_data                  # noqa: E402
from src.env import build_env                                                 # noqa: E402
from src.gfn.build import build_gfn                                           # noqa: E402
from src.gfn.rollout_worker_net import RolloutWorkerNet                       # noqa: E402
from src.model.edges_model.continuous.network_heads import head_stats_read_and_reset   # noqa: E402

lo, hi = map(int, a.epochs.split('-'))
cfg = get_cfg_defaults(); cfg.merge_from_file(a.cfg)
seqs = load_sequences(a.seqs); cfg = correct_cfg_data(seqs, 1, cfg)
env = build_env(cfg, seqs)
if hasattr(env, 'reward_fn') and hasattr(env.reward_fn, 'scale'):
    env.reward_fn.scale = 1.0                                   # temperature 1 (annealing finished long before epoch 195)
gen = build_gfn(cfg, env, a.device, ddp=False)
worker = RolloutWorkerNet(env)
lam = (lambda b: [float(env.lambda_eval)] * b) if env.lambda_conditioning else (lambda b: None)   # as GFNEvaluatorNet
rows = []
for ep in range(lo, hi + 1):
    p = os.path.join(a.ckpt_dir, 'checkpoint_%06d.pt' % ep)
    if not os.path.exists(p):
        continue
    d = torch.load(p, map_location='cpu')
    gen.load_state_dict(d['generator_state_dict'], strict=True); gen.eval()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    head_stats_read_and_reset()
    ls, lr, lpf, lpb, nret = [], [], [], [], []
    with torch.no_grad():
        for _ in range(0, a.n, a.chunk):
            data, _ = worker.rollout(gen, a.chunk, generate_full_trajectories=False, lambdas=lam(a.chunk))
            ls.append(data['log_scores'].double().cpu()); lr.append(torch.as_tensor(data['log_rewards']).double().cpu())
            lpf.append(data['log_pf'].double().cpu())
            lpb.append(data['log_pb'].double().cpu()); nret.append(data['n_ret'])
    hs = head_stats_read_and_reset()
    ls, lr, lpf, lpb, nret = (torch.cat(ls).numpy(), torch.cat(lr).numpy(), torch.cat(lpf).numpy(), torch.cat(lpb).numpy(),
                              np.concatenate(nret))
    sd = d['generator_state_dict']
    logz = float(gen.log_Z())
    resid = logz + lpf - lpb - lr                                # TB residual at T = 1
    adam = d.get('opt_state_dict', {}).get('state', {})
    steps = sorted({float(v['step']) for v in adam.values() if isinstance(v, dict) and 'step' in v}) if adam else []
    r = {'epoch': ep, 'log_Z': logz, 'log_score_mean': float(ls.mean()), 'log_score_median': float(np.median(ls)),
         'log_score_min': float(ls.min()), 'log_score_max': float(ls.max()), 'frac_log_score_below_-10000': float((ls < -1e4).mean()),
         'log_R_mean': float(lr.mean()), 'mean_n_ret': float(nret.mean()), 'log_pf_mean': float(lpf.mean()), 'tb_residual_mean': float(resid.mean()),
         'tb_residual_sq_mean': float((resid ** 2).mean()), 'adam_steps': steps[:3], **hs,
         'param_absmax': float(max(v.abs().max() for v in sd.values() if torch.is_tensor(v) and v.is_floating_point())),
         'any_nonfinite_param': bool(any(not torch.isfinite(v).all() for v in sd.values() if torch.is_tensor(v) and v.is_floating_point()))}
    rows.append(r)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump({'config': a.cfg, 'ckpt_dir': a.ckpt_dir, 'n_trajectories': a.n, 'rows': rows}, open(a.out, 'w'), indent=1)
first_bad = next((r['epoch'] for r in rows if r['frac_log_score_below_-10000'] > 0.5), None)
print('first checkpoint with a majority of catastrophic samples (log score < -10000):', first_bad)
