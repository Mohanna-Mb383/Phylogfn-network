# DS1 controlled KNN ablation — report (COMPLETE, target 2 epochs per arm)

| | KNN disabled | KNN k=5 |
|---|---|---|
| epochs completed | 2 | 2 |
| checkpoints | 2 | 2 |
| final MLL mean | -9158.235 | -8237.323 |
| final MLL sd (repeats) | 83.608 | 82.518 |
| best per-epoch MLL | -8716.008 | -8138.143 |
| epoch of best MLL | 1 | 0 |
| MLL, last 10 epochs | -8986.934 | -8220.008 |
| Pearson r (common set), last 10 | 0.7953 | 0.7537 |
| mean R, last 10 | 1.921 | 1.995 |
| TB loss, last 10 | 4.697e+06 | 5.944e+06 |
| log Z, last epoch | -12545.69 | -12193.11 |
| divergent epochs | 1 | 1 |
| first divergent epoch | 1 | 1 |
| rejected updates | 0 | 0 |
| total wall (h) | 0.10 | 0.09 |
| peak GPU MB | — | — |

**Paired final-MLL delta (on − off):** 920.913 ± 166.127 over 2 evaluation seeds (same sign in all: True).

> ONE training seed per arm. The repeats only measure the Monte-Carlo noise of the MLL estimator for these two trained models; they say nothing about seed-to-seed training variability, so no claim about KNN in general follows from this delta.

## Identity of the two arms

- code_sha256: identical
- dataset_sha256: identical
- initial_params_sha256: identical
- seed: identical
- torch: identical
- cuda: identical
- gpu: identical
- host: identical
- python: identical
- numpy: identical
- cudnn_deterministic: identical
- cudnn_benchmark: identical
- init_state: identical
- env: identical
- resolved run configs differ only in ENV.NETWORK.KNN.ENABLED: True
