#!/usr/bin/env python
"""Seeded training batches in ONE repo -> everything needed to prove two implementations equivalent.

  python rollout_fingerprint.py <repo> <cfg.yaml> <DS1.pickle> <out.pt> --ckpt <checkpoint.pt> --best <best_networks.pt> \
         [--batches 3] [--device cpu] [--epoch 199] [--temperature 1.075] [--seed 11] [--opt-step] \
         [--fast on|off|verify] [--set KEY VALUE ...]

Recorded per batch
  * every action of every trajectory (on-policy AND replay), serialised generically: type string + all int/str/bool
    fields (discrete) + all float fields (continuous) -> explicit STOP or any other action type is compared as well
  * per rollout step: SHA-256 + counts of every boolean / mask / candidate tensor returned by prepare_rollout_inputs
  * merge-case histogram (env.merge_case return values), R histogram, action-type histogram, empty-KNN-candidate rows
  * log_pf, log_pb, log_rewards, log_scores, lambdas (if present), loss, full gradient
  * Gaussian distribution parameters created during the batch (sum/max/min of loc & scale, non-finite counts)
  * with --opt-step: the fork's own generator.update_model() is called and the full parameter change is recorded
Replay inputs: --best is COPIED to a temp file for each run, so both repos start from the identical buffer.
--ckpt is loaded with strict=True (model) and the optimizer state is loaded too; failure aborts.
"""
import argparse, hashlib, os, random, shutil, sys, time, tempfile
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument('repo'); ap.add_argument('cfg'); ap.add_argument('seqs'); ap.add_argument('out')
ap.add_argument('--ckpt', default=''); ap.add_argument('--best', default='')
ap.add_argument('--batches', type=int, default=3); ap.add_argument('--device', default='cpu')
ap.add_argument('--epoch', type=int, default=199); ap.add_argument('--temperature', type=float, default=1.075)
ap.add_argument('--seed', type=int, default=11); ap.add_argument('--opt-step', action='store_true')
ap.add_argument('--fast', default='', help='sets PHYLOGFN_FAST_FEATURES (only meaningful in the optimised repo)')
ap.add_argument('--allow-no-ckpt', action='store_true', help='smoke tests only: random init with fixed seed')
ap.add_argument('--set', nargs='*', default=[])
a = ap.parse_args()
for k in ('cfg', 'seqs', 'out'):
    setattr(a, k, os.path.abspath(getattr(a, k)))
a.ckpt = os.path.abspath(a.ckpt) if a.ckpt else ''
a.best = os.path.abspath(a.best) if a.best else ''
if not a.ckpt and not a.allow_no_ckpt:
    sys.exit('--ckpt is required (use --allow-no-ckpt only for smoke tests)')
if a.fast:
    os.environ['PHYLOGFN_FAST_FEATURES'] = a.fast
sys.path.insert(0, os.path.abspath(a.repo)); os.chdir(os.path.abspath(a.repo))
from src.configs.defaults import get_cfg_defaults
from src.utils.utils import load_sequences, correct_cfg_data
from src.env import build_env
from src.gfn.build import build_gfn
from src.gfn.rollout_worker_net import RolloutWorkerNet
from src.gfn.training_data_loader_net import TrainingDataLoaderNet
import train_net as T


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def sync():
    if a.device.startswith('cuda'):
        torch.cuda.synchronize()


# ------------------------------------------------------------------ Gaussian parameter recorder
GAUSS = []
_orig_normal = torch.distributions.Normal.__init__


def _rec_normal(self, loc, scale, validate_args=None):
    if torch.is_tensor(scale) and torch.is_tensor(loc):
        l, s = loc.detach().double(), scale.detach().double()
        GAUSS.append((float(l.nan_to_num(0).sum()), float(s.nan_to_num(0).sum()), float(s.max()) if s.numel() else 0.0,
                      float(s.min()) if s.numel() else 0.0, int((~torch.isfinite(l)).sum() + (~torch.isfinite(s)).sum()),
                      int(s.numel())))
    _orig_normal(self, loc, scale, validate_args=validate_args)


torch.distributions.Normal.__init__ = _rec_normal

seed_all(a.seed)
cfg = get_cfg_defaults(); cfg.merge_from_file(a.cfg)
if a.set:
    cfg.merge_from_list(a.set)
seqs = load_sequences(a.seqs); cfg = correct_cfg_data(seqs, 1, cfg)
env = build_env(cfg, seqs)
if hasattr(env, 'to'):
    env.to(a.device)
gen = build_gfn(cfg, env, a.device, ddp=False)
ckpt_info = None
if a.ckpt:
    d = torch.load(a.ckpt, map_location='cpu')
    gen.load_state_dict(d['generator_state_dict'], strict=True)
    if 'opt_state_dict' in d:
        gen.opt.load_state_dict(d['opt_state_dict'])
    h = hashlib.sha256(open(a.ckpt, 'rb').read()).hexdigest()
    ckpt_info = {'path': a.ckpt, 'sha256': h}
mh = hashlib.sha256()
for k, v in sorted(gen.state_dict().items()):
    mh.update(k.encode()); mh.update(v.detach().cpu().contiguous().numpy().tobytes())
rw = RolloutWorkerNet(env)
tmpdir = tempfile.mkdtemp(prefix='fp_')
best = os.path.join(tmpdir, 'best.pt')
if a.best:
    shutil.copyfile(a.best, best)
loader = TrainingDataLoaderNet(cfg, env, rw, best)
env.reward_fn.scale = a.temperature
ex = T.generate_exploration_spec(cfg.GFN.TRAINING_DATA_LOADER.EXPLORATION, a.epoch)

# ------------------------------------------------------------------ step-level recorders (pure wrappers)
STEP = []
_prep = env.prepare_rollout_inputs


def _prep_rec(*args, **kw):
    out = _prep(*args, **kw)
    rec = {}
    if isinstance(out, dict):
        for key, v in out.items():
            if torch.is_tensor(v) and (v.dtype == torch.bool or 'mask' in key.lower() or 'cand' in key.lower()):
                vv = v.detach().cpu().contiguous()
                rec[key] = (hashlib.sha256(vv.numpy().tobytes()).hexdigest()[:16], tuple(vv.shape),
                            float(vv.double().sum()))
        legal = next((out[k] for k in out if torch.is_tensor(out[k]) and k.lower() in ('action_mask', 'masks', 'mask',
                                                                                        'legal_mask')), None)
        cand = next((out[k] for k in out if torch.is_tensor(out[k]) and 'cand' in k.lower()), None)
        if legal is not None and cand is not None and legal.shape == cand.shape:
            lg, cd = legal.bool().cpu(), cand.bool().cpu()
            rec['_empty_candidate_rows'] = int(((lg & cd).sum(-1) == 0)[lg.sum(-1) > 0].sum())
    STEP.append(rec)
    return out


env.prepare_rollout_inputs = _prep_rec
CASES = []
_mc = env.merge_case


def _mc_rec(*args, **kw):
    r = _mc(*args, **kw)
    if sys._getframe(1).f_code.co_name == 'apply_action':     # count only the case actually used for a transition
        CASES.append(int(r))
    return r


env.merge_case = _mc_rec


def ser_action(x):
    disc, cont = [], []
    if not isinstance(x, dict):
        return (('raw', repr(x)),), ()
    for k in sorted(x):
        v = x[k]
        if isinstance(v, (bool, np.bool_, str)) or (isinstance(v, (int, np.integer)) and not isinstance(v, bool)):
            disc.append((k, v if isinstance(v, str) else int(v)))
        elif isinstance(v, (float, np.floating)):
            cont.append(float(v))
        elif isinstance(v, (tuple, list)):
            cont.extend(float(e) for e in v)
        elif torch.is_tensor(v):
            cont.extend(float(e) for e in v.detach().cpu().double().flatten())
        else:
            disc.append((k, repr(v)))
    return tuple(disc), tuple(cont)


res = {'model_sha256': mh.hexdigest(), 'ckpt': ckpt_info, 'device': a.device, 'torch': torch.__version__,
       'args': vars(a), 'batches': [], 'fast_env_var': os.environ.get('PHYLOGFN_FAST_FEATURES')}
for bi in range(a.batches):
    spec = loader.generate_random_spec(ex, bi) if ex is not None else None
    seed_all(a.seed * 1000 + bi)
    STEP.clear(); CASES.clear(); GAUSS.clear()
    if a.device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    sync(); t0 = time.perf_counter()
    data, trajs = loader.generate_batch(gen, spec)
    sync(); t1 = time.perf_counter()
    loss = gen.get_loss_from_rollout_outputs(data)
    gen.opt.zero_grad(set_to_none=True)
    loss.backward()
    sync(); t2 = time.perf_counter()
    grad = torch.cat([p.grad.detach().flatten().double().cpu() for p in gen.parameters() if p.grad is not None])
    delta = None
    if a.opt_step:
        before = [p.detach().clone() for p in gen.parameters()]
        gen.loss = loss                                # the fork's update_model reads self.loss
        gen.update_model()
        delta = torch.cat([(p.detach() - b).flatten().double().cpu() for p, b in zip(gen.parameters(), before)])
    gen.opt.zero_grad(set_to_none=True)
    acts = [[ser_action(x) for x in getattr(t, 'actions', [])] for t in trajs]
    types = {}
    for t in acts:
        for d_, _ in t:
            ty = dict(d_).get('type', '?')
            types[ty] = types.get(ty, 0) + 1
    tens = {}
    for key, v in data.items():
        if torch.is_tensor(v) and v.numel() == len(trajs) and v.dtype.is_floating_point:
            tens[key] = v.detach().double().cpu()
        elif isinstance(v, (list, np.ndarray)) and len(v) == len(trajs):
            try:
                tens[key] = torch.as_tensor(np.asarray(v, dtype=np.float64))
            except Exception:                                   # noqa: BLE001
                pass
    lam_states = []
    for t in trajs:
        s = getattr(t, 'current_state', None)
        lam_states.append(tuple(sorted((k, float(getattr(s, k))) for k in dir(s) if 'lam' in k.lower() and
                                       isinstance(getattr(s, k, None), (int, float)))) if s is not None else ())
    g = np.array(GAUSS) if GAUSS else np.zeros((0, 6))
    res['batches'].append({
        'actions': acts, 'action_types': types, 'step_masks': list(STEP), 'merge_cases': np.bincount(CASES, minlength=4).tolist(),
        'tensors': tens, 'loss': float(loss.detach()), 'grad': grad, 'param_delta': delta,
        'gauss': {'loc_sum': float(g[:, 0].sum()), 'scale_sum': float(g[:, 1].sum()), 'scale_max': float(g[:, 2].max()) if len(g) else 0.0,
                  'scale_min': float(g[:, 3].min()) if len(g) else 0.0, 'nonfinite': int(g[:, 4].sum()), 'n': int(g[:, 5].sum())},
        'lambda_states': lam_states, 'fast_stats': dict(getattr(env, '_fast_features_stats', {}) or {}),
        'rollout_s': t1 - t0, 'loss_backward_s': t2 - t1,
        'peak_gpu_MB': torch.cuda.max_memory_allocated() / 2 ** 20 if a.device.startswith('cuda') else None})
    print('batch %d: %d traj, types %s, cases %s, rollout %.3fs, loss %.6f, fast %s' % (
        bi, len(trajs), types, res['batches'][-1]['merge_cases'], t1 - t0, float(loss),
        {k: v for k, v in res['batches'][-1]['fast_stats'].items() if k in ('hit_merge', 'hit_ret', 'miss')}), flush=True)
shutil.rmtree(tmpdir, ignore_errors=True)
torch.save(res, a.out)
