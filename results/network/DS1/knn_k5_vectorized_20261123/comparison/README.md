# DS1: KNN vs No-KNN — 300 Epoch Comparison

## Experiments

- Dataset: DS1
- Training objective: Trajectory Balance (TB)
- Without KNN: original DS1 TB baseline
- With KNN: November 23, 2026, k=5 experiment
- Training range: epochs 0–299 for both runs

## Comparison Figures

1. compare_mll_epochs_0_299.png
2. compare_pearson_epochs_0_299.png
3. compare_mean_r_epochs_0_299.png

All three figures use recorded values for 300 epochs.

## Final Results (Epoch 299)

| Metric | Without KNN | With KNN |
|---|---:|---:|
| MLL | -7043.032 | -7154.572 |
| Pearson r | 0.9747 | 0.7830 |
| Mean reticulation count | 2.0000 | 0.1982 |

## Limitations

These are historical runs, not a fully controlled paired experiment.

Other metrics could not be matched by the current comparison
script using the baseline CSV. Their original sources require
further inspection.

The results do not establish that KNN alone caused the differences.

The September 2026 KNN-only experiment is excluded.
