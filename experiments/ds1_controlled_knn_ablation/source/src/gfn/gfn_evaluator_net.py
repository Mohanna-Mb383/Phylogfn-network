"""
Evaluator for PhyloGFN-Net (network counterpart of gfn_evaluator.py).

* marginal log-likelihood: the same importance-weighted lower bound as PhyloGFN (eq. 5)
      log P(Y) >= E log [ p(G) (1/K) sum_i P_B(tau_i | x_i) R(x_i) / P_F(tau_i) ]
  with the topology prior p(G) = exp(-lambda_R R(G)) / Z_lambda.  The environment already
  puts exp(-lambda_R R) into R(x) (`log_score`), so only -log Z_lambda is added here
  (PhyloGFN adds -log (2n-5)!! for its uniform prior over unrooted trees).
* Pearson correlation between the sampler's log-probability of a fixed set of networks
  (estimated by importance sampling over backward paths, eq. S1) and their log-reward.
"""
import os
import contextlib
import pickle
import numpy as np
import torch
import random
from tqdm import tqdm
from scipy.stats import pearsonr
from src.utils.level1_counts import log_topology_prior_normalizer


class GFNEvaluatorNet(object):

    def __init__(self, evaluation_cfg, rollout_worker, generator, states=None, verbose=True):
        self.env = rollout_worker.env
        self.rollout_worker = rollout_worker
        self.generator = generator
        self.evaluation_cfg = evaluation_cfg
        self.verbose = verbose
        self.states = states if states is not None else self.generate_initial_states()
        self.set_lambda(self.env.lambda_eval)
        # [ablation] fixed networks shared by all compared runs (see defaults: COMMON_STATES_PATH)
        path = evaluation_cfg.get('COMMON_STATES_PATH', '')
        self.common_networks = pickle.load(open(path, 'rb')) if path else None
        self.common_seed = int(evaluation_cfg.get('COMMON_SEED', 12345))

    def set_lambda(self, lambda_r):
        """λ used for evaluation (λ-conditioned policy: sweep it; otherwise it is the fixed LAMBDA_R)"""
        self.lambda_r = float(lambda_r)
        self.log_z_prior = log_topology_prior_normalizer(self.env.n_leaves, self.env.r_max, self.lambda_r,
                                                         self.env.prior_type, self.env.prior_w)

    def generate_initial_states(self):
        trajs = self.env.sample(self.evaluation_cfg.STATES_NUM, True)
        return [x.current_state for x in trajs]

    def evaluate_marginal_likelihood(self, traj_size=1024, chunk=None):
        # chunk only bounds memory (number of trajectories rolled out at once). Default 256 = historical value; the
        # PHYLOGFN_EVAL_CHUNK override exists ONLY for low-memory CPU smoke tests and is never set for the real runs.
        if chunk is None:
            chunk = int(os.environ.get('PHYLOGFN_EVAL_CHUNK', 256))
        assert traj_size % chunk == 0, 'traj_size must be a multiple of chunk'
        with torch.no_grad():
            lw = []
            n_ret = []
            for _ in range(0, traj_size, chunk):
                b = min(chunk, traj_size)
                data, _ = self.rollout_worker.rollout(self.generator, b, generate_full_trajectories=False,
                                                      lambdas=self._lambdas(b))
                # any normalised backward policy gives a valid bound: the learned P_B when there is one
                lw.append(data['log_scores'].to(data['log_pf']) + data['log_pb'] - data['log_pf'])
                n_ret.append(data['n_ret'])
            lw = torch.cat(lw)
            mll = torch.logsumexp(lw, dim=0) - np.log(len(lw)) - self.log_z_prior
            n_ret = np.concatenate(n_ret)
            return mll.item(), {'mean_R': float(n_ret.mean()), 'hist_R': np.bincount(n_ret, minlength=self.env.r_max + 1).tolist()}

    def evaluate_gfn_quality_pearsonr(self, states=None):
        states = self.states if states is None else states
        logp, logr = [], []
        trajs_num = self.evaluation_cfg.TRAJECTORIES_PER_STATES
        for state in (tqdm(states) if self.verbose else states):
            net = state.network
            input_actions_set = [self.env.sample_backward_from_network(net)[0] for _ in range(trajs_num)]
            with torch.no_grad():
                data, _ = self.rollout_worker.rollout(self.generator, trajs_num, generate_full_trajectories=False,
                                                      input_actions_set=input_actions_set, lambdas=self._lambdas(trajs_num))
                # importance sampling over backward paths drawn UNIFORMLY: the proposal density is the uniform one
                est = torch.logsumexp(data['log_pf'] - data['log_pb_uniform'], dim=0) - np.log(trajs_num)
            logp.append(est.item())
            logr.append(float(data['log_rewards'][0]))
        return logp, logr, pearsonr(logp, logr)[0]

    def evaluate_gfn_quality(self, estimate_mll):
        logp, logr, r = self.evaluate_gfn_quality_pearsonr()
        ret = {'log_prob_reward': [logp, logr], 'log_pearsonr': r}
        if estimate_mll:
            mll, extra = self.evaluate_marginal_likelihood(1024)
            ret['mll'] = mll
            ret.update(extra)
        # default: ONE rollout of 256 (historical, bit-identical). PHYLOGFN_EVAL_CHUNK (low-memory CPU smoke only)
        # splits it; that changes the random stream, so it is never set for the real runs.
        c = int(os.environ.get('PHYLOGFN_EVAL_CHUNK', 256))
        assert 256 % c == 0
        trajs, n_ret = [], []
        with torch.no_grad():
            for _ in range(256 // c):
                data, tr = self.rollout_worker.rollout(self.generator, c, generate_full_trajectories=True,
                                                       lambdas=self._lambdas(c))
                trajs += tr; n_ret.append(data['n_ret'])
        data = {'n_ret': np.concatenate(n_ret)}
        states = [t.current_state for t in trajs]
        scores = [s.log_score for s in states]
        ret['gfn_samples_result'] = {
            'states': states, 'log_scores': scores,
            'log_scores_mean': float(np.mean(scores)), 'log_scores_std': float(np.std(scores)),
            'log_scores_min': float(np.min(scores)), 'log_scores_max': float(np.max(scores)),
            'sampled_R': np.bincount(data['n_ret'], minlength=self.env.r_max + 1).tolist(),
        }
        return ret

    def evaluate_common_pearsonr(self, seed_offset=0):
        """Pearson r on the shared fixed networks; seeded, and every RNG state is restored afterwards so the
        training random stream is unaffected.  Returns (r, logp, logr)."""
        if not self.common_networks:
            return None, [], []
        logp, logr = [], []
        trajs_num = self.evaluation_cfg.TRAJECTORIES_PER_STATES
        with rng_isolated(self.common_seed + seed_offset):
            for net in self.common_networks:
                input_actions_set = [self.env.sample_backward_from_network(net)[0] for _ in range(trajs_num)]
                with torch.no_grad():
                    data, _ = self.rollout_worker.rollout(self.generator, trajs_num, generate_full_trajectories=False,
                                                          input_actions_set=input_actions_set, lambdas=self._lambdas(trajs_num))
                    est = torch.logsumexp(data['log_pf'] - data['log_pb_uniform'], dim=0) - np.log(trajs_num)
                logp.append(est.item())
                logr.append(float(data['log_rewards'][0]))
        return pearsonr(logp, logr)[0], logp, logr

    def seeded_marginal_likelihood(self, seed, traj_size=1024):
        """evaluate_marginal_likelihood under a fixed seed (RNG state restored afterwards)"""
        with rng_isolated(seed):
            return self.evaluate_marginal_likelihood(traj_size)

    def _lambdas(self, b):
        return [self.lambda_r] * b if self.env.lambda_conditioning else None

    def update_states_set(self, states):
        random.shuffle(states)
        self.states = states[:self.evaluation_cfg.STATES_NUM]


@contextlib.contextmanager
def rng_isolated(seed):
    """run a block with python/numpy/torch(/cuda) seeded to `seed`, then restore all previous RNG states"""
    py, npst, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    random.seed(seed); np.random.seed(seed % (2 ** 32)); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        yield
    finally:
        random.setstate(py); np.random.set_state(npst); torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
