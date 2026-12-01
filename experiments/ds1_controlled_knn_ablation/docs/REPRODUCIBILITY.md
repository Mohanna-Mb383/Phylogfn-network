# Reproducibility protocol

## What is identical between the two arms (and how it is proven)

| Item | Mechanism | Proof |
|---|---|---|
| Source code | one tree (`source/`), used by both arms | `code_sha256` in each `run_meta.json`; report checks equality |
| Config | `tools/make_configs.py` derives `ds1_knn_off.yaml` / `ds1_knn_on.yaml` from one canonical config | 230 resolved keys compared; only `ENV.NETWORK.KNN.ENABLED` differs (`reports/config_comparison.json`); re-checked on the run's own `config.yaml` (only the run-ID field `OUTPUT_PATH` excluded) |
| Data | DS1.pickle sha256 `dbdaed72…729c` | `dataset_sha256` in `run_meta.json`; preflight check |
| Initial parameters (incl. log Z) | `configs/init_state.pt`, loaded strictly by both arms | `initial_params_sha256` equal in both arms |
| RNG at step 0 | `set_seed(1)` again after loading the init state (python, numpy, torch, CUDA) | resume test + identical init sha |
| Evaluation | fixed 30-network common set (Pearson); final MLL from 10 repeats with fixed seeds SEED·100003+i, RNG isolated | `final_mlls_detail.json` (seeds listed) |
| Exploration protocol | off-policy ε-greedy with the same schedule in both arms (`EXPLORATION_IN_POLICY: False`) | tests: sampling distributions + recorded log P_F in 5 modes |
| Numerical protections | UpdateMonitor, GRAD_CLIP 10, `LOG_SCALE_MAX` 20 | same config keys (proof above) |
| Environment | same conda env, GPU, host | `run_meta.json`: torch, CUDA, GPU, host, python, numpy, cuDNN flags |

## Deliberate changes relative to the November config (applied to both arms)

1. **`ENV.NETWORK.KNN.EXPLORATION_IN_POLICY: False`.** This removes the exploration confound (AUDIT F1).
2. **`COMMON_STATES_PATH`.** This adds a comparable Pearson r (AUDIT F2).
3. **`EVALUATION_FINAL_MLL_REPEATS: 10`** (previously 3).
4. **`OUTPUT_PATH`** is set per run.

Everything else equals the November config. That includes:
- seed 1;
- 300 epochs × 200 steps;
- the LR schedule (cosine with restarts);
- temperature annealing 16 → 1 by epoch 200;
- ε schedule 0.5 → 0.001 over 150 epochs;
- K = 5, EXACT cosine k-mer 4.

## Remaining nondeterminism (not controlled)

- **CUDA kernels.** Atomics in scatter/index_add, cuBLAS split-K and cuDNN algorithm choice make GPU float results run-to-run nondeterministic at the last bits. These bits can amplify over 60 000 steps. Two runs of the *same* arm can therefore differ, so **a single seed cannot separate the KNN effect from this noise**. The report says so.
- **Deterministic algorithms are not forced.** Some ops have no deterministic implementation and would fail, and forcing them changes the speed. The cuDNN flags are recorded.
- **Contended GPU.** Another user's job changes wall times but not results. The timings in the report are labelled using `gpu_monitor.csv`.
- **CPU smoke memory knob.** `PHYLOGFN_EVAL_CHUNK` is used only in low-memory CPU smoke tests. `run_arm.sh` unsets it, and `run_meta.json` records all `PHYLOGFN_*` variables.

## Single-seed caveat

One training seed per arm gives one sample of each training outcome. The 10 final-MLL repeats only measure evaluation noise for these two trained models. A claim that KNN helps or hurts in general needs several training seeds per arm. Run them as `runs/seed_<s>` by changing `SEED` in both configs (the proof is re-run by `make_configs.py`).
