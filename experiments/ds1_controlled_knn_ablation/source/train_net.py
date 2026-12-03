"""
Train PhyloGFN-Net (level-1 phylogenetic networks) -- the network counterpart of train.py.

Usage:
    train_net.py <cfg_path> <sequences_path> <output_path> [--quiet] [--device=<dev>] [--seed=<s>] [--init-state=<p>] [--run-dir] [--resume]

Options:
    <cfg_path>          config path (see src/configs/network_cfgs/)
    <sequences_path>    .pickle / .fa sequences (same formats as train.py)
    <output_path>       output folder
    --device=<dev>      'cuda' or 'cpu' [default: cpu]
    --seed=<s>          random seed (torch, numpy, random); overrides cfg.SEED [default: -1]
    --quiet             no progress bar
    --init-state=<p>    [ablation] load this generator state (strict) before training, then re-seed; optimizer starts fresh
    --run-dir           [ablation] use <output_path> exactly (no timestamp prefix); refuses a non-empty run unless --resume
    --resume            [ablation] continue the run in <output_path> after its last completed epoch (needs --run-dir)

Kept from train.py: epsilon-greedy exploration schedule, reward-temperature annealing
(with the log Z rescaling trick), replay buffer of best networks, checkpoints, MLL and
Pearson-r evaluation.  Removed: DDP / AMP (single device prototype).
"""
import os
import sys
import socket
import json
import time
import random
import pickle
import hashlib
import datetime
import shutil
import numpy as np
import torch
from tqdm import tqdm
from docopt import docopt

from src.configs.defaults import get_cfg_defaults
from src.utils.utils import correct_cfg_data, load_sequences, schedule, cascading_schedule
from src.env import build_env
from src.gfn.build import build_gfn
from src.utils.update_monitor import UpdateMonitor
from src.gfn.rollout_worker_net import RolloutWorkerNet
from src.gfn.training_data_loader_net import TrainingDataLoaderNet
from src.gfn.gfn_evaluator_net import GFNEvaluatorNet
from src.model.edges_model.continuous.network_heads import head_stats_read_and_reset


def generate_exploration_spec(exploration_cfg, epoch):
    """same as train.py: per-epoch start/end values of the epsilon (or temperature) schedule"""
    assert exploration_cfg.METHOD in ['EPS_ANNEALING', 'TEMPERATURE_ANNEALING', 'NONE']
    if exploration_cfg.METHOD == 'NONE':
        return None
    start_value, end_value = exploration_cfg.START_VALUE, exploration_cfg.END_VALUE
    anneal_type, T = exploration_cfg.ANNEAL_TYPE, exploration_cfg.T
    return {
        'exploration_method': exploration_cfg.METHOD,
        'start_value': schedule(start_value, end_value, T, epoch, type=anneal_type),
        'end_value': schedule(start_value, end_value, T, epoch + 1, type=anneal_type),
    }


def current_temperature(t_cfg, epoch):
    if t_cfg.ANNEAL_TYPE == 'CASCADING':
        return cascading_schedule(t_cfg.CASCADING_SCHEDULE, epoch)
    if t_cfg.INVERSE_TEMPERATURE_ANNEALING:
        return schedule(t_cfg.START_VALUE, t_cfg.END_VALUE, t_cfg.T, epoch, type=t_cfg.ANNEAL_TYPE)
    return 1.0 / schedule(1 / t_cfg.START_VALUE, 1 / t_cfg.END_VALUE, t_cfg.T, epoch, type=t_cfg.ANNEAL_TYPE)


def set_seed(seed):
    """proposal, code-status slide: fixed seeds for exact comparisons"""
    if seed is None or int(seed) < 0:
        return
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def state_dict_sha256(sd):
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _atomic(path, write):
    tmp = path + '.tmp'
    write(tmp)
    os.replace(tmp, path)


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(st):
    random.setstate(st['python']); np.random.set_state(st['numpy']); torch.set_rng_state(st['torch'])
    if st.get('cuda') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st['cuda'])


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def run_identity(cfg, sequences_path):
    """hashes that must be identical between the two arms (code, data) or differ only in KNN.ENABLED (config)"""
    root = os.path.dirname(os.path.abspath(__file__))
    files = sorted(os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs
                   if f.endswith('.py') and '__pycache__' not in d)
    code = hashlib.sha256()
    for f in files:
        code.update(f.encode()); code.update(_sha256_file(os.path.join(root, f)).encode())
    return {'code_sha256': code.hexdigest(), 'code_files': len(files), 'code_root': root,
            'config_sha256': hashlib.sha256(cfg.dump().encode()).hexdigest(),
            'dataset_sha256': _sha256_file(sequences_path), 'dataset': os.path.abspath(sequences_path),
            'host': socket.gethostname(), 'python': sys.version.split()[0], 'numpy': np.__version__,
            'cudnn_deterministic': bool(torch.backends.cudnn.deterministic), 'cudnn_benchmark': bool(torch.backends.cudnn.benchmark),
            'argv': sys.argv, 'env': {k: v for k, v in os.environ.items() if k.startswith(('PHYLOGFN_', 'CUBLAS_', 'CUDA_VISIBLE'))},
            'start_time': time.time()}


def reward_type_at(schedule_cfg, default, epoch):
    """ENV.REWARD.SCHEDULE = [[epoch, type], ...]: the reward type in force at `epoch`"""
    current = default
    for e, t in sorted((int(e), str(t)) for e, t in schedule_cfg):
        if epoch >= e:
            current = t
    return current


def train(cfg, sequences_path, output_path, device='cpu', verbose=True, init_state=None, resume=False):
    set_seed(cfg.SEED)
    all_seqs = load_sequences(sequences_path)
    env = build_env(cfg, all_seqs)
    env.to(device)
    reward_schedule = list(cfg.ENV.REWARD.SCHEDULE)
    if reward_schedule:
        env.set_reward_type(reward_type_at(reward_schedule, cfg.ENV.REWARD.TYPE, 0))
    generator = build_gfn(cfg, env, device, ddp=False)
    meta = {'seed': int(cfg.SEED), 'device': str(device), 'torch': torch.__version__, 'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0) if str(device).startswith('cuda') else None}
    meta.update(run_identity(cfg, sequences_path))
    if init_state:
        d = torch.load(init_state, map_location='cpu')
        generator.load_state_dict(d['generator_state_dict'], strict=True)      # all shared parameters incl. log Z
        meta['init_state'] = os.path.abspath(init_state)
        set_seed(cfg.SEED)                    # identical RNG state at the start of training in every arm
    meta['initial_params_sha256'] = state_dict_sha256(generator.state_dict())
    rollout_worker = RolloutWorkerNet(env)
    data_loader = TrainingDataLoaderNet(cfg, env, rollout_worker, os.path.join(output_path, 'best_networks.pt'))
    evaluator = GFNEvaluatorNet(cfg.GFN.MODEL.EVALUATION, rollout_worker, generator, verbose=verbose)

    training_cfg = cfg.GFN.TRAINING_DATA_LOADER
    t_cfg = training_cfg.TEMPERATURE_ANNEALING
    history = []
    start_epoch = 0
    state_path = os.path.join(output_path, 'train_state.pt')
    if resume:
        ts = torch.load(state_path, map_location='cpu')
        last = int(ts['epoch'])
        generator.load(os.path.join(output_path, 'checkpoints', 'checkpoint_%06d.pt' % last), strict=True)
        history = [r for r in pickle.load(open(os.path.join(output_path, 'history.pkl'), 'rb')) if r['epoch'] <= last]
        evaluator.states = ts['eval_states']
        if reward_schedule:
            env.set_reward_type(ts['reward_type'])
        env.reward_fn.scale = ts['temperature']
        set_rng_state(ts['rng'])
        start_epoch = last + 1
        saved = ts.get('meta', {})
        for k in ('code_sha256', 'config_sha256', 'dataset_sha256'):      # never continue a run with other code/config/data
            if k in saved and saved[k] != meta[k]:
                raise RuntimeError(f'--resume refused: {k} differs from the interrupted run ({saved[k]} != {meta[k]})')
        meta = dict(saved or meta, resumed_at_epoch=start_epoch,
                    resumes=list(saved.get('resumes', [])) + [{'epoch': start_epoch, 'time': time.time(), 'host': meta['host']}])
        print(f'[resume] continuing after epoch {last} (temperature {env.reward_fn.scale}, log Z {generator.log_Z():.3f})')
    _atomic(os.path.join(output_path, 'run_meta.json'), lambda t: json.dump(meta, open(t, 'w'), indent=1))
    monitor = UpdateMonitor(generator, output_path)
    for epoch in range(start_epoch, training_cfg.EPOCHS_NUM):
        t_epoch = time.time()
        if str(device).startswith('cuda'):
            torch.cuda.reset_peak_memory_stats()
        if reward_schedule:
            # proposal R4: anneal the reward function (PARSIMONY -> QUARTET -> LIKELIHOOD);
            # the replay buffer scores and log Z refer to the old reward -> re-initialise both at a switch
            new_type = reward_type_at(reward_schedule, cfg.ENV.REWARD.TYPE, epoch)
            if new_type != env.reward_type:
                if verbose:
                    print(f'epoch {epoch}: reward {env.reward_type} -> {new_type}')
                env.set_reward_type(new_type)
                generator.reinit_log_Z()
                data_loader.rescore_buffer()
        if t_cfg.TEMPERATURE_ANNEALING:
            temperature = current_temperature(t_cfg, epoch)
            if temperature != env.reward_fn.scale:
                # PhyloGFN trick: log Z scales with 1/temperature -> rescale the estimate
                current_log_z = generator.compute_log_Z().item() * (env.reward_fn.scale / temperature)
                torch.nn.init.constant_(generator._Z, current_log_z / 256)
                env.reward_fn.scale = temperature
        exploration_specs = generate_exploration_spec(training_cfg.EXPLORATION, epoch)
        head_stats_read_and_reset()                                  # diagnostics of THIS epoch's training samples only
        iterator = data_loader.build_epoch_iterator(generator, exploration_specs)
        splits = training_cfg.MINI_BATCH_SPLITS
        losses = []
        bar = tqdm(total=data_loader.steps_per_epoch, desc=f'Epoch {epoch + 1}', leave=True) if verbose else None
        for t, ((batch, trajs), random_spec) in enumerate(iterator):
            generator.accumulate_loss(batch, splits)
            if (t + 1) % splits == 0:
                info = generator.update_model()
                monitor.after_update(epoch, t, info)
                losses.append(info['loss'])
                if generator.scheduler is not None and cfg.GFN.MODEL.LR_SCHEDULER.TYPE != 'STEP':
                    generator.scheduler.step(epoch + t / data_loader.steps_per_epoch)
                if bar is not None:
                    bar.update(1)
                    bar.set_description(f'Epoch {epoch + 1} loss {info["loss"]:.3f} logZ {generator.log_Z():.2f} '
                                        f'R-mean {batch["n_ret"].mean():.2f} best {max(x.log_score for x in data_loader.best) if data_loader.best else float("nan"):.2f}')
        if bar is not None:
            bar.close()
        if generator.loss != 0:
            generator.update_model()
        train_s = time.time() - t_epoch
        head = head_stats_read_and_reset()
        _atomic(os.path.join(output_path, 'checkpoints', 'checkpoint_%06d.pt' % epoch), generator.save)
        if data_loader.best_state_batch_size > 0:
            _atomic(data_loader.best_path, lambda t: pickle.dump(data_loader.best, open(t, 'wb')))
        record = {'epoch': epoch, 'loss_mean': float(np.mean(losses)) if losses else None, 'log_Z': generator.log_Z(),
                  'temperature': env.reward_fn.scale,
                  'loss_median': float(np.median(losses)) if losses else None,
                  'loss_max': float(np.max(losses)) if losses else None,
                  'lr': [float(g['lr']) for g in generator.opt.param_groups], 'train_wall_s': train_s}
        record.update(head)
        if epoch % cfg.GFN.MODEL.EVALUATION.EVALUATION_FREQ == 0:
            ev = evaluator.evaluate_gfn_quality(True)
            record.update({'mll': ev['mll'], 'pearsonr': ev['log_pearsonr'], 'mean_R': ev['mean_R'],
                           'hist_R': ev['hist_R'], 'sampled_log_score_mean': ev['gfn_samples_result']['log_scores_mean']})
            evaluator.update_states_set(evaluator.states + ev['gfn_samples_result']['states'])
            if evaluator.common_networks:
                rc, lpc, lrc = evaluator.evaluate_common_pearsonr()
                record.update({'pearsonr_common': float(rc), 'common_logp': lpc, 'common_logr': lrc})
            print(f'Epoch {epoch}: MLL {ev["mll"]:.3f}  PearsonR {ev["log_pearsonr"]:.3f}  '
                  f'mean R {ev["mean_R"]:.2f}  R histogram {ev["hist_R"]}'
                  + (f'  PearsonR(common) {record["pearsonr_common"]:.3f}' if 'pearsonr_common' in record else ''))
        record.update(monitor.end_epoch(epoch))
        record['epoch_wall_s'] = time.time() - t_epoch
        record['peak_gpu_MB'] = torch.cuda.max_memory_allocated() / 2 ** 20 if str(device).startswith('cuda') else None
        history.append(record)
        _atomic(os.path.join(output_path, 'history.pkl'), lambda t: pickle.dump(history, open(t, 'wb')))
        _atomic(state_path, lambda t: torch.save({'epoch': epoch, 'temperature': env.reward_fn.scale,
                                                 'reward_type': getattr(env, 'reward_type', None), 'rng': rng_state(),
                                                 'eval_states': evaluator.states, 'meta': meta}, t))
        _atomic(os.path.join(output_path, 'progress.json'),
                lambda t: json.dump({'epoch_done': epoch, 'epochs': training_cfg.EPOCHS_NUM, 'time': time.time(),
                                     'epoch_wall_s': record['epoch_wall_s']}, open(t, 'w')))
        if os.environ.get('PHYLOGFN_TEST_CRASH_AFTER_EPOCH') == str(epoch):   # tests only: simulate a crash here
            print(f'[test] simulated crash after epoch {epoch}'); sys.stdout.flush(); os._exit(75)
    repeats = int(cfg.GFN.MODEL.EVALUATION_FINAL_MLL_REPEATS)
    detail = []
    for i in range(repeats):                                          # identical seeds in every compared run
        m, extra = evaluator.seeded_marginal_likelihood(seed=int(cfg.SEED) * 100003 + i, traj_size=1024)
        detail.append(dict(extra, mll=m, seed=int(cfg.SEED) * 100003 + i))
    final = [d['mll'] for d in detail]
    print('Final MLL: mean {:.3f} std {:.3f} ({} estimates of 1024 trajectories)'.format(np.mean(final), np.std(final), repeats))
    pickle.dump(final, open(os.path.join(output_path, 'final_mlls.p'), 'wb'))
    json.dump(detail, open(os.path.join(output_path, 'final_mlls_detail.json'), 'w'), indent=1)
    json.dump({'completed_epochs': training_cfg.EPOCHS_NUM, 'final_mll_mean': float(np.mean(final)),
               'final_mll_std': float(np.std(final, ddof=1)) if len(final) > 1 else 0.0, 'time': time.time()},
              open(os.path.join(output_path, 'DONE.json'), 'w'), indent=1)
    return history


if __name__ == '__main__':
    args = docopt(__doc__)
    all_seqs = load_sequences(args['<sequences_path>'])
    cfg = get_cfg_defaults()
    cfg.merge_from_file(args['<cfg_path>'])

    _knn = cfg.ENV.NETWORK.get('KNN', None)

    if _knn is not None and _knn.ENABLED and cfg.GFN.TRAINING_DATA_LOADER.EXPLORATION.METHOD == 'TEMPERATURE_ANNEALING':

        raise ValueError('KNN + EXPLORATION.METHOD=TEMPERATURE_ANNEALING: actions would be sampled from softmax(logits/T) but scored with the eps-mixture log P_F. Use EPS_ANNEALING.')

    cfg = correct_cfg_data(all_seqs, 1, cfg)
    if args['--seed'] is not None and int(args['--seed']) >= 0:
        cfg.SEED = int(args['--seed'])
    out = args['<output_path>']
    if args['--run-dir']:
        out = os.path.abspath(out)
        has_ckpt = os.path.isdir(os.path.join(out, 'checkpoints')) and os.listdir(os.path.join(out, 'checkpoints'))
        if args['--resume']:
            if not os.path.isfile(os.path.join(out, 'train_state.pt')):
                raise SystemExit('--resume: no train_state.pt in %s' % out)
        elif has_ckpt:
            raise SystemExit('%s already contains checkpoints; use --resume or a new directory' % out)
    else:
        if args['--resume']:
            raise SystemExit('--resume requires --run-dir')
        parts = out.split(os.path.sep)
        parts[-1] = datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + parts[-1]
        out = os.path.sep.join(parts)
    cfg.OUTPUT_PATH = out
    os.makedirs(os.path.join(out, 'checkpoints'), exist_ok=True)
    if not args['--resume']:
        cfg.dump(stream=open(os.path.join(out, 'config.yaml'), 'w'))
    train(cfg, args['<sequences_path>'], out, device=args['--device'], verbose=not args['--quiet'],
          init_state=args['--init-state'], resume=bool(args['--resume']))
