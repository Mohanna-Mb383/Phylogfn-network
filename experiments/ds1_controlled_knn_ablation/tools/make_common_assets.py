#!/usr/bin/env python
"""Create the two assets that BOTH arms share:
  1. common_eval_networks.pkl : STATES_NUM networks drawn once (uniform random legal construction, fixed seed) on which
     'pearsonr_common' is measured in every run;
  2. init_state.pt            : one initial generator state (all trainable parameters incl. log Z), loaded strictly by
     both arms (optimizer state is NOT included; each arm starts Adam fresh).

  python tools/make_common_assets.py --source <ablation>/source --cfg <configs/ds1_knn_off.yaml> --seqs <DS1.pickle> \
         --out <ablation>/configs [--seed 1] [--n-states 30]
Also verifies that the KNN-on model has exactly the same parameter names/shapes (strict load) and reports hashes.
"""
import argparse, hashlib, json, os, pickle, random, sys
import numpy as np

ap = argparse.ArgumentParser()
for k in ('--source', '--cfg', '--seqs', '--out'):
    ap.add_argument(k, required=True)
ap.add_argument('--seed', type=int, default=1); ap.add_argument('--n-states', type=int, default=0)
ap.add_argument('--skip-states', action='store_true')
a = ap.parse_args()
for _k in ('source', 'cfg', 'seqs', 'out'):
    setattr(a, _k, os.path.abspath(getattr(a, _k)))
sys.path.insert(0, a.source); os.chdir(a.source)
import torch                                                         # noqa: E402
from src.configs.defaults import get_cfg_defaults                    # noqa: E402
from src.utils.utils import load_sequences, correct_cfg_data          # noqa: E402
from src.env import build_env                                         # noqa: E402
from src.gfn.build import build_gfn                                   # noqa: E402


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def sd_sha(sd):
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode()); h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


seqs = load_sequences(a.seqs)
cfg = get_cfg_defaults(); cfg.merge_from_file(a.cfg); cfg = correct_cfg_data(seqs, 1, cfg)
assert not cfg.ENV.NETWORK.KNN.ENABLED, 'build the shared assets from the KNN-off config'
os.makedirs(a.out, exist_ok=True)
rep = {}
# ---- 1. common evaluation networks
if not a.skip_states:
    seed_all(a.seed + 777)
    env = build_env(cfg, seqs)
    n = a.n_states or int(cfg.GFN.MODEL.EVALUATION.STATES_NUM)
    trajs = env.sample(n, True)
    nets = [t.current_state.network for t in trajs]
    p = os.path.join(a.out, 'common_eval_networks.pkl')
    pickle.dump(nets, open(p, 'wb'))
    rep['common_eval_networks'] = {'path': p, 'n': len(nets), 'sha256': hashlib.sha256(open(p, 'rb').read()).hexdigest(),
                                   'n_reticulations': [int(x.num_reticulations()) for x in nets],
                                   'log_scores': [float(x.log_score) for x in nets], 'seed': a.seed + 777}
# ---- 2. initial generator state
seed_all(a.seed)
env = build_env(cfg, seqs)
gen = build_gfn(cfg, env, 'cpu', ddp=False)
sd = {k: v.detach().cpu().clone() for k, v in gen.state_dict().items()}
p = os.path.join(a.out, 'init_state.pt')
torch.save({'generator_state_dict': sd, 'seed': a.seed, 'built_from': os.path.abspath(a.cfg)}, p)
rep['init_state'] = {'path': p, 'file_sha256': hashlib.sha256(open(p, 'rb').read()).hexdigest(),
                     'params_sha256': sd_sha(sd), 'n_tensors': len(sd),
                     'n_parameters': int(sum(v.numel() for v in sd.values())), 'log_Z_init': float(sd['_Z'].sum())}
# ---- strict compatibility with the KNN-on model
cfg_on = cfg.clone(); cfg_on.ENV.NETWORK.KNN.ENABLED = True
seed_all(a.seed)
env_on = build_env(cfg_on, seqs)
gen_on = build_gfn(cfg_on, env_on, 'cpu', ddp=False)
own_on = sd_sha(gen_on.state_dict())
res = gen_on.load_state_dict(sd, strict=True)
rep['knn_on_compatibility'] = {'strict_load': 'OK', 'same_param_names_and_shapes':
                               {k: tuple(v.shape) for k, v in gen_on.state_dict().items()} == {k: tuple(v.shape) for k, v in sd.items()},
                               'independent_seeded_init_identical': own_on == rep['init_state']['params_sha256'],
                               'after_load_sha256': sd_sha(gen_on.state_dict())}
json.dump(rep, open(os.path.join(a.out, 'common_assets.json'), 'w'), indent=1)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ('log_scores',)} for k, v in rep.items()}, indent=1))
