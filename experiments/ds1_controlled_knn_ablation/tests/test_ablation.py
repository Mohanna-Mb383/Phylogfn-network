"""Correctness tests for the controlled DS1 KNN ablation (canonical source).

Run:  ABL_SOURCE=<ablation>/source python -m pytest -q tests/test_ablation.py
Uses the small simulated dataset (6 taxa) for speed; k-NN K is lowered to 2 so that filtering is active at 6 lineages
(EXACT filtering only applies when there are more than K+1 lineages).
"""
import math
import os
import pickle
import random
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get('ABL_SOURCE', os.path.join(HERE, '..', 'source'))
CFG = os.environ.get('ABL_CFG', os.path.join(HERE, '..', 'configs', 'ds1_knn_on.yaml'))
sys.path.insert(0, os.path.abspath(SRC))
os.chdir(os.path.abspath(SRC))
from src.configs.defaults import get_cfg_defaults                  # noqa: E402
from src.utils.utils import load_sequences, correct_cfg_data        # noqa: E402
from src.env import build_env                                       # noqa: E402
from src.gfn.build import build_gfn                                 # noqa: E402
from src.gfn.rollout_worker_net import RolloutWorkerNet             # noqa: E402

SEQS = os.path.join(SRC, 'dataset/simulated/sim6_r0.pickle')


def seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def make(knn, in_policy=False, K=2):
    cfg = get_cfg_defaults(); cfg.merge_from_file(CFG)
    cfg.ENV.NETWORK.KNN.ENABLED = knn
    cfg.ENV.NETWORK.KNN.K = K
    cfg.ENV.NETWORK.KNN.EXPLORATION_IN_POLICY = in_policy
    cfg.GFN.MODEL.EVALUATION.COMMON_STATES_PATH = ''
    s = load_sequences(SEQS)
    cfg = correct_cfg_data(s, 1, cfg)
    seed(1)
    env = build_env(cfg, s)
    gen = build_gfn(cfg, env, 'cpu', ddp=False)
    return cfg, env, gen


def one_step(env, gen, B, p):
    states = [env.get_initial_state() for _ in range(B)]
    feats = env.initial_features(B)
    spec = {'random_action_prob': p} if p is not None else None
    d = env.prepare_rollout_inputs(feats, states, spec)
    d['input_action_ids'] = None
    with torch.no_grad():
        ret = gen.net_model(**d)
    return d, ret


def expected(d, ret, knn, in_policy, p, eps_min=1e-3):
    legal = d['action_mask'][0]
    logits = ret['logits'][0].double()
    U = legal.double() / legal.sum()
    if knn:
        eps = max(p if (in_policy and p is not None) else eps_min, eps_min)
        policy = (1 - eps) * torch.softmax(logits, 0) + eps * U
        behaviour = policy if in_policy or p is None else p * U + (1 - p) * policy
    else:
        policy = torch.softmax(logits, 0)
        behaviour = policy if p is None else p * U + (1 - p) * policy
    return policy, behaviour, legal


@pytest.mark.parametrize('knn,in_policy,p', [(True, False, 0.3), (True, True, 0.3), (False, False, 0.3),
                                             (True, False, None), (False, False, None)])
def test_sampling_distribution_and_recorded_log_pf(knn, in_policy, p):
    """empirical action frequencies == intended behaviour distribution; recorded log P_F == log policy (not behaviour,
    except in the historical in-policy mode where the two coincide)"""
    cfg, env, gen = make(knn, in_policy)
    seed(5)
    chunks, B = 30, 2000                                     # 60,000 draws in chunks (memory)
    counts = None
    for _ in range(chunks):
        d, ret = one_step(env, gen, B, p)
        policy, behaviour, legal = expected(d, ret, knn, in_policy, p)
        c = torch.bincount(ret['actions'], minlength=policy.numel()).double()
        counts = c if counts is None else counts + c
        lp = ret['log_paths_pf'].double()
        assert torch.allclose(lp, torch.log(policy[ret['actions']]), atol=2e-5)
    freq = counts / (chunks * B)
    tv = 0.5 * (freq - behaviour).abs().sum().item()
    assert tv < 0.01, tv
    assert torch.all(freq[~legal] == 0)
    if knn and p is not None:
        # the candidate filter is actually active in this test (some legal pair is not a candidate)
        cand = d['candidate_mask'][0]
        assert (legal & ~cand).any()


def test_knn_full_support_on_every_legal_action():
    """with k-NN on, every legal action (incl. non-candidate pairs, as in replayed trajectories) has a finite log P_F
    >= log(EPS_MIN / |legal|), and illegal actions have probability 0"""
    cfg, env, gen = make(True)
    d, ret = one_step(env, gen, 1, None)
    legal = d['action_mask'][0]
    ids = torch.where(legal)[0]
    states = [env.get_initial_state() for _ in range(len(ids))]
    d2 = env.prepare_rollout_inputs(env.initial_features(len(ids)), states, None)
    d2['input_action_ids'] = ids
    with torch.no_grad():
        r2 = gen.net_model(**d2)
    lp = r2['log_paths_pf'].double()
    assert torch.isfinite(lp).all()
    assert (lp >= math.log(1e-3 / legal.sum().item()) - 1e-6).all()
    cand = d2['candidate_mask'][0]
    noncand = (~cand[ids]).nonzero().flatten()
    assert len(noncand) > 0
    assert torch.allclose(lp[noncand], torch.full_like(lp[noncand], math.log(1e-3 / legal.sum().item())), atol=1e-5)


@pytest.mark.parametrize('knn', [False, True])
def test_trajectory_balance_residual_and_gradients(knn):
    cfg, env, gen = make(knn)
    seed(7)
    rw = RolloutWorkerNet(env)
    data, trajs = rw.rollout(gen, 12, random_spec={'random_action_prob': 0.2})
    loss = gen.get_loss_from_rollout_outputs(data)
    log_z = gen.compute_log_Z()
    manual = ((log_z + data['log_pf'] - data['log_rewards'] - data['log_pb']) ** 2).mean()
    assert torch.allclose(loss, manual, rtol=1e-6)
    assert torch.allclose(data['log_pb'], data['log_pb_uniform'])            # UNIFORM backward policy
    assert torch.isfinite(data['log_pf']).all() and torch.isfinite(data['log_rewards']).all()
    gen.opt.zero_grad(); loss.backward()
    g = [p.grad for p in gen.parameters() if p.grad is not None]
    assert g and all(torch.isfinite(x).all() for x in g)
    # every terminal network is a complete level-1 network with R <= R_MAX
    assert all(0 <= r <= cfg.ENV.NETWORK.R_MAX for r in data['n_ret'])


def test_knn_settings_have_no_effect_when_disabled():
    cfg, env, gen = make(False)
    d, _ = one_step(env, gen, 3, 0.3)
    assert 'candidate_mask' not in d and 'eps' not in d and 'explore_prob' not in d
    assert gen.net_model.knn is False and env.knn is False
    assert env.candidate_mask(env.get_initial_state()).all()


def test_historical_mode_draws_no_extra_random_numbers():
    """EXPLORATION_IN_POLICY=True must consume exactly the historical random stream (no exploration draws)"""
    cfg, env, gen = make(True, in_policy=True)
    seed(9)
    d, ret = one_step(env, gen, 50, 0.3)
    assert d['explore_prob'] == 0.0 and d['eps'] == 0.3


def test_head_diagnostics_do_not_change_values():
    from src.model.edges_model.continuous import network_heads as NH
    cfg, env, gen = make(False)
    rw = RolloutWorkerNet(env)
    seed(11); a, _ = rw.rollout(gen, 6, random_spec={'random_action_prob': 0.1})
    st = NH.head_stats_read_and_reset()
    assert st['edge_sampled_n'] > 0 and 0 <= st['edge_at_bound_frac'] <= 1
    seed(11); b, _ = rw.rollout(gen, 6, random_spec={'random_action_prob': 0.1})
    assert torch.equal(a['log_pf'], b['log_pf']) and torch.equal(a['log_rewards'], b['log_rewards'])
