#!/usr/bin/env python
"""How much of the LEGAL merge space does EXACT k-NN filtering keep, by merge case, along construction paths on DS1?

  python tools/knn_candidate_coverage.py --source <source> --cfg <configs/ds1_knn_on.yaml> --seqs <DS1.pickle> \
         --out <reports/knn_candidate_coverage.json> [--trajectories 100] [--seed 1]

Random legal construction paths (uniform legal actions, the env's own random_action); at every visited state:
legal merge pairs by case (0 closed-closed, 1/2 one side open, 3 closing a reticulation), and how many of them are
k-NN candidates.  Non-candidate legal actions keep probability EPS_MIN/|legal| in the policy (full support, but the
policy CANNOT raise their probability: the representable policy family is restricted).
"""
import argparse, collections, json, os, random, sys
import numpy as np

ap = argparse.ArgumentParser()
for k in ('--source', '--cfg', '--seqs', '--out'):
    ap.add_argument(k, required=True)
ap.add_argument('--trajectories', type=int, default=100); ap.add_argument('--seed', type=int, default=1)
a = ap.parse_args()
for k in ('source', 'cfg', 'seqs', 'out'):
    setattr(a, k, os.path.abspath(getattr(a, k)))
sys.path.insert(0, a.source); os.chdir(a.source)
import torch                                                     # noqa: E402
from src.configs.defaults import get_cfg_defaults                # noqa: E402
from src.utils.utils import load_sequences, correct_cfg_data      # noqa: E402
from src.env import build_env                                     # noqa: E402

random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
cfg = get_cfg_defaults(); cfg.merge_from_file(a.cfg)
seqs = load_sequences(a.seqs); cfg = correct_cfg_data(seqs, 1, cfg)
assert cfg.ENV.NETWORK.KNN.ENABLED
env = build_env(cfg, seqs)
legal_by_case = collections.Counter(); cand_by_case = collections.Counter()
by_n = collections.defaultdict(lambda: [0, 0])          # lineages -> [legal pairs, candidate pairs]
states_with_open_closing_noncand = 0; states_with_closing = 0; n_states = 0
for t in range(a.trajectories):
    s = env.get_initial_state()
    while not s.is_done:
        legal = env.legal_actions(s)
        cand = env.candidate_mask(s)
        L = s.lineages
        n_states += 1
        closing_legal = closing_cand = 0
        for p in np.where(legal[:env.n_pairs])[0]:
            i, j = int(env.pair_rows[p]), int(env.pair_cols[p])
            c = int(env.merge_case(L[i], L[j]))
            legal_by_case[c] += 1
            cand_by_case[c] += int(cand[p])
            by_n[len(L)][0] += 1; by_n[len(L)][1] += int(cand[p])
            if c == 3:
                closing_legal += 1; closing_cand += int(cand[p])
        if closing_legal:
            states_with_closing += 1
            states_with_open_closing_noncand += int(closing_cand == 0)
        a_ = env.random_action(s)
        s, _, _ = env.apply_action(s, a_, None)
res = {
    'trajectories': a.trajectories, 'states_visited': n_states, 'k': cfg.ENV.NETWORK.KNN.K,
    'legal_merge_pairs_by_case': dict(legal_by_case), 'candidate_merge_pairs_by_case': dict(cand_by_case),
    'candidate_fraction_by_case': {c: cand_by_case[c] / legal_by_case[c] for c in legal_by_case},
    'candidate_fraction_all_merges': sum(cand_by_case.values()) / max(sum(legal_by_case.values()), 1),
    'states_with_a_legal_closing_merge': states_with_closing,
    'of_which_no_closing_merge_is_a_candidate': states_with_open_closing_noncand,
    'by_number_of_lineages': {int(n): {'legal_pairs': v[0], 'candidate_pairs': v[1], 'fraction': v[1] / max(v[0], 1)}
                              for n, v in sorted(by_n.items())},
}
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(res, open(a.out, 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'by_number_of_lineages'}, indent=1))
