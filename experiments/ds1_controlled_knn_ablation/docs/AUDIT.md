# Source audit for the controlled DS1 KNN ablation

## Basis

The canonical implementation (`source/`) starts from the code snapshot that produced the November DS1 KNN run (repository commits 360abb6 and a10b70e, `results/network/DS1/knn_k5_vectorized_20261123/code_snapshot`). Backup files (`*.pre_fast`, `*.pre_knn_fix`, `*.before_nan_guard`) were removed. Both arms run **this one tree**: the historical no-KNN loop (`~/phylogfn`) is not used for either arm.

**Proof of equivalence.** "Historical mode" (the November config, KNN on and KNN off) is bitwise identical to the November snapshot: same actions, log P_F, losses and gradients after one optimiser step, rtol 0 (`reports/sandbox_tests/historical_mode_equivalence_knn{True,False}.txt`). The canonical code changes nothing unless a new option is set.

## Files reviewed

- `train_net.py`
- `src/env/phylo_network_env.py`
- `fast_features.py`
- `tb_gfn_net.py`
- `rollout_worker_net.py`
- `training_data_loader_net.py`
- `continuous_mixture.py`
- `network_heads.py`
- `update_monitor.py`
- `one_step_network_model.py`
- `gfn_evaluator_net.py`
- the manifests

## Findings that affect the ablation

| # | Finding | Effect | Action |
|---|---|---|---|
| F1 | **Exploration confound.** With KNN on, the exploration schedule ε_t (0.5 → 0.001 over 150 epochs) is the mixture weight *inside* P_F (`eps = random_spec['random_action_prob']`, env), so log P_F includes the exploration. With KNN off, ε_t is off-policy ε-greedy and log P_F is the policy softmax. | For ~150 epochs the two arms optimise different objectives, so "KNN" would not be the only variable. | New option `ENV.NETWORK.KNN.EXPLORATION_IN_POLICY` (default True = historical). The ablation sets it to False in **both** configs: KNN-on then uses ε = EPS_MIN inside the policy and the same off-policy ε-greedy as KNN-off. It is inert when KNN is off (tested). |
| F2 | **Pearson confound.** The evaluator's state set is refreshed from each run's own samples, so the Pearson r of the two arms is computed on different networks. | Not comparable between arms. | Added `pearsonr_common` on 30 fixed networks (`configs/common_eval_networks.pkl`), the same set for both arms, under an isolated RNG. The old Pearson is still recorded. |
| F3 | Clipped Gaussian scored with the unclipped density (`network_heads.py` l. 42, 89) | log P_F is not the density of the clipped value at the bounds. | **Not changed** (it would change the model). Identical in both arms; see NUMERICAL_REPORT. |
| F4 | Log-scale clamp at 20 is hard-coded | It zeroes the gradient at the cap; candidate cause of the November collapse. | Made configurable; value 20 unchanged. |
| F5 | KNN support | Non-candidate legal actions keep probability EPS_MIN/\|legal\| (full support); an empty candidate set falls back to the full legal set. | Verified by tests. On DS1 (k=5), 37.5 % of legal merges are candidates. |
| F6 | Final MLL used the global RNG; 3 repeats | Not reproducible across arms. | 10 repeats, each under a fixed evaluation seed (SEED·100003+i), RNG isolated. This allows paired deltas. |
| F7 | No resumable state | A crash would mean restarting. | Atomic checkpoint, history and RNG state every epoch; `--resume` is bit-identical (tested). Resume is refused if code, config or data hashes differ. |
| F8 | Unused keys on the network path: NUM_WORKERS, PIN_MEMORY, RANDOM_ACTION_PROB, FIXED_STATES | None. There is no DataLoader worker RNG. | Documented. |

### KNN candidate coverage on DS1 (k=5)

From `reports/knn_candidate_coverage.json`: 100 uniform random paths, 2 982 states. Case 0 = closed–closed, 1/2 = one side open, 3 = closing a reticulation.

| merge case | candidate fraction |
|---|---|
| 0 | 0.354 |
| 1 | 0.560 |
| 2 | 0.446 |
| 3 | 0.906 |

- 131 of 1 565 states with a legal closing merge had none among the candidates.
- In those states, closing has probability ≤ EPS_MIN·(closing count)/|legal| under KNN-on.

This is a real, inherent property of KNN filtering. It is one of the things the ablation measures, not a bug.

## G3 ("anchor found 0 times")

The G3 patch targets the replay loop. The snapshot's loop already has the post-edit form:
- `elif a['type'] == 'ret'`
- `env.action_id(a)` with one argument

The edit was a performance-only change, so skipping it is correct. It was not applied.

## Not modified

The historical directories, results, checkpoints and branches, and the November run directory: the divergence probe only reads it.
