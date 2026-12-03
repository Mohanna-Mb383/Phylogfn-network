#!/usr/bin/env python
"""Build the canonical DS1 configuration and the two ablation arms, and PROVE they differ only in KNN.ENABLED.

  python tools/make_configs.py --source <ablation>/source --november <Nov config.yaml> --seqs <DS1.pickle> \
         --common-states <ablation>/configs/common_eval_networks.pkl --out <ablation>/configs [--log-scale-max 20.0]

Writes ds1_shared.yaml, ds1_knn_off.yaml, ds1_knn_on.yaml (fully resolved, as train_net.py would resolve them) and
reports/config_comparison.json.  Exit code != 0 if any specification check or the equality proof fails.
"""
import argparse, hashlib, json, os, sys

ap = argparse.ArgumentParser()
ap.add_argument('--source', required=True); ap.add_argument('--november', required=True)
ap.add_argument('--seqs', required=True); ap.add_argument('--common-states', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--report', default='')
ap.add_argument('--log-scale-max', type=float, default=20.0)
ap.add_argument('--final-mll-repeats', type=int, default=10)
a = ap.parse_args()
src = os.path.abspath(a.source)
sys.path.insert(0, src)
from src.configs.defaults import get_cfg_defaults                      # noqa: E402
from src.utils.utils import load_sequences, correct_cfg_data            # noqa: E402

# ------------------------------------------------------------------ the experiment as specified (checked, not imposed)
SPEC = {
    'SEED': 1, 'AMP': False,
    'ENV.ENVIRONMENT_TYPE': 'ONE_STEP_LEVEL1_NETWORK', 'ENV.SEQUENCE_TYPE': 'DNA_WITH_GAP',
    'ENV.NETWORK.R_MAX': 2, 'ENV.NETWORK.LAMBDA_R': 1.0,
    'ENV.EVOLUTION_MODEL.COMPUTE_PRIOR': True, 'ENV.EVOLUTION_MODEL.PRIOR_LAMBDA': 10.0,
    'ENV.REWARD.C': 0.0, 'ENV.REWARD.RESHAPE_METHOD': 'EXPONENTIAL', 'ENV.REWARD.SCALE': 1.0,
    'GFN.LOSS_TYPE': 'TB', 'GFN.BACKWARD_MODELING': 'UNIFORM', 'GFN.NORMALIZE_LIKELIHOOD': True,
    'GFN.CONDITION_ON_SCALE': False,
    'GFN.MODEL.ARCH': 'TRANSFORMER', 'GFN.MODEL.LR_MODEL': 0.0001, 'GFN.MODEL.LR_Z': 0.01, 'GFN.MODEL.GRAD_CLIP': 10,
    'GFN.MODEL.L2_REG': 0, 'GFN.MODEL.LOSS_FN': 'MSE', 'GFN.MODEL.USE_LR_SCHEDULER': True,
    'GFN.MODEL.TRANSFORMER.DEPTH': 6, 'GFN.MODEL.TRANSFORMER.NUM_HEADS': 4, 'GFN.MODEL.TRANSFORMER.MLP_RATIO': 2,
    'GFN.MODEL.TRANSFORMER.DROP_RATE': 0.0, 'GFN.MODEL.TRANSFORMER.ATTN_DROP_RATE': 0.0,
    'GFN.TRAINING_DATA_LOADER.EPOCHS_NUM': 300, 'GFN.TRAINING_DATA_LOADER.STEPS_PER_EPOCH': 200,
    'GFN.TRAINING_DATA_LOADER.GFN_BATCH_SIZE': 64, 'GFN.TRAINING_DATA_LOADER.MINI_BATCH_SPLITS': 1,
    'GFN.TRAINING_DATA_LOADER.EXPLORATION.METHOD': 'EPS_ANNEALING',
    'GFN.TRAINING_DATA_LOADER.EXPLORATION.START_VALUE': 0.5, 'GFN.TRAINING_DATA_LOADER.EXPLORATION.END_VALUE': 0.001,
    'GFN.TRAINING_DATA_LOADER.EXPLORATION.ANNEAL_TYPE': 'LINEAR', 'GFN.TRAINING_DATA_LOADER.EXPLORATION.T': 150,
    'GFN.TRAINING_DATA_LOADER.TEMPERATURE_ANNEALING.TEMPERATURE_ANNEALING': True,
    'GFN.TRAINING_DATA_LOADER.TEMPERATURE_ANNEALING.START_VALUE': 16.0,
    'GFN.TRAINING_DATA_LOADER.TEMPERATURE_ANNEALING.END_VALUE': 1.0,
    'GFN.TRAINING_DATA_LOADER.TEMPERATURE_ANNEALING.T': 200,
    'GFN.TRAINING_DATA_LOADER.TEMPERATURE_ANNEALING.ANNEAL_TYPE': 'LINEAR',
    'GFN.TRAINING_DATA_LOADER.TEMPERATURE_ANNEALING.INVERSE_TEMPERATURE_ANNEALING': True,
    'ENV.NETWORK.KNN.K': 5, 'ENV.NETWORK.KNN.EMBEDDING': 'KMER', 'ENV.NETWORK.KNN.KMER_K': 4,
    'ENV.NETWORK.KNN.METRIC': 'COSINE', 'ENV.NETWORK.KNN.MODE': 'EXACT', 'ENV.NETWORK.KNN.PROPAGATION': 'DIRICHLET',
    'ENV.NETWORK.KNN.EPS_EVAL': 0.001, 'ENV.NETWORK.KNN.EPS_MIN': 0.001,
}
# ------------------------------------------------------------------ deliberate, documented changes vs. November
ABLATION = {
    'ENV.NETWORK.KNN.EXPLORATION_IN_POLICY': False,      # same exploration protocol in both arms (see report)
    'GFN.MODEL.EVALUATION.COMMON_STATES_PATH': os.path.abspath(a.common_states),   # common-set Pearson
    'GFN.MODEL.EVALUATION_FINAL_MLL_REPEATS': a.final_mll_repeats,                  # evaluation only
    'GFN.MODEL.EDGES_MODELING.MIXTURE.LOG_SCALE_MAX': a.log_scale_max,              # 20.0 = November cap
    'GFN.MODEL.RETICULATION_MODELING.LOG_SCALE_MAX': a.log_scale_max,
    'OUTPUT_PATH': '',
}
RUN_ID_KEYS = {'OUTPUT_PATH'}


def get(c, k):
    for p in k.split('.'):
        c = c[p]
    return c


def setv(c, k, v):
    ps = k.split('.')
    for p in ps[:-1]:
        c = c[p]
    c[ps[-1]] = v


def flat(c, pre=''):
    out = {}
    for k, v in c.items():
        if hasattr(v, 'items'):
            out.update(flat(v, pre + k + '.'))
        else:
            out[pre + k] = v.copy() if isinstance(v, list) else v
    return out


def resolve(path):
    """exactly what train_net.py does: defaults <- file <- correct_cfg_data"""
    c = get_cfg_defaults(); c.merge_from_file(path)
    return correct_cfg_data(load_sequences(a.seqs), 1, c)


def sha(d):
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


os.makedirs(a.out, exist_ok=True)
seqs = load_sequences(a.seqs)
nov = get_cfg_defaults(); nov.merge_from_file(a.november)
nov_flat = flat(nov)
shared = nov.clone()
for k, v in ABLATION.items():
    setv(shared, k, v)
shared = correct_cfg_data(seqs, 1, shared)
spec_checks = {k: {'required': v, 'november': nov_flat.get(k, '<missing>'), 'canonical': get(shared, k)} for k, v in SPEC.items()}
spec_fail = {k: x for k, x in spec_checks.items() if x['canonical'] != x['required'] or x['november'] != x['required']}
paths = {}
for name, enabled in (('ds1_shared', True), ('ds1_knn_off', False), ('ds1_knn_on', True)):
    c = shared.clone()
    c.ENV.NETWORK.KNN.ENABLED = enabled
    p = os.path.join(a.out, name + '.yaml')
    c.dump(stream=open(p, 'w'))
    paths[name] = p
R = {n: flat(resolve(p)) for n, p in paths.items()}
off, on = R['ds1_knn_off'], R['ds1_knn_on']
keys = sorted(set(off) | set(on))
diff = {k: {'knn_off': off.get(k, '<missing>'), 'knn_on': on.get(k, '<missing>')} for k in keys
        if off.get(k, '<missing>') != on.get(k, '<missing>')}
unexpected = {k: v for k, v in diff.items() if k != 'ENV.NETWORK.KNN.ENABLED' and k not in RUN_ID_KEYS}
nov_vs_canon = {k: {'november': nov_flat.get(k, '<missing>'), 'canonical': on.get(k, '<missing>')}
                for k in sorted(set(nov_flat) | set(on)) if nov_flat.get(k, '<missing>') != on.get(k, '<missing>')}
norm = lambda d: {k: v for k, v in d.items() if k != 'ENV.NETWORK.KNN.ENABLED' and k not in RUN_ID_KEYS}  # noqa: E731
report = {
    'equality_proof': {'differing_keys': sorted(diff), 'unexpected_differences': unexpected,
                       'passed': (not unexpected) and set(diff) <= {'ENV.NETWORK.KNN.ENABLED'} | RUN_ID_KEYS
                       and diff.get('ENV.NETWORK.KNN.ENABLED') == {'knn_off': False, 'knn_on': True},
                       'sha256_resolved_without_knn_enabled': {'knn_off': sha(norm(off)), 'knn_on': sha(norm(on))},
                       'n_keys_compared': len(keys)},
    'specification_checks': {'all_passed': not spec_fail, 'failed': spec_fail, 'n_checked': len(SPEC)},
    'deliberate_changes_vs_november': nov_vs_canon,
    'config_files_sha256': {n: hashlib.sha256(open(p, 'rb').read()).hexdigest() for n, p in paths.items()},
    'inputs': {'november_config': os.path.abspath(a.november), 'seqs': os.path.abspath(a.seqs),
               'seqs_sha256': hashlib.sha256(open(a.seqs, 'rb').read()).hexdigest()},
    'effective_learning_rates_note': 'USE_LR_SCHEDULER=True with LR_SCHEDULER.TYPE=%s overrides LR_MODEL/LR_Z: %s' % (
        on['GFN.MODEL.LR_SCHEDULER.TYPE'], {k: on[k] for k in on if k.startswith('GFN.MODEL.LR_SCHEDULER.' + on['GFN.MODEL.LR_SCHEDULER.TYPE'] + '.')}),
}
rp = a.report or os.path.join(os.path.dirname(os.path.abspath(a.out)), 'reports', 'config_comparison.json')
os.makedirs(os.path.dirname(rp), exist_ok=True)
json.dump(report, open(rp, 'w'), indent=1, default=str)
print('specification checks: %d/%d passed' % (len(SPEC) - len(spec_fail), len(SPEC)))
for k, x in spec_fail.items():
    print('   FAIL', k, x)
print('equality proof:', 'PASSED' if report['equality_proof']['passed'] else 'FAILED',
      '| differing keys:', sorted(diff), '| keys compared:', len(keys))
print('deliberate changes vs November:', json.dumps(nov_vs_canon, default=str))
print('report:', rp)
sys.exit(0 if report['equality_proof']['passed'] and not spec_fail else 1)
