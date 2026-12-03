# PhyloGFN-Network

This research branch organizes earlier PhyloGFN-Network code alongside the DS1 controlled KNN ablation.
The original `main` branch is not changed by this branch.

## Repository structure

| Path | Description |
| --- | --- |
| [`legacy/phylogfn_network_pre_ablation/`](legacy/phylogfn_network_pre_ablation/) | Previous MAIN code, datasets, figures and historical results preserved together |
| [`experiments/ds1_controlled_knn_ablation/`](experiments/ds1_controlled_knn_ablation/) | Existing DS1 controlled-ablation source, configurations, tests, scripts, and documentation |
| [`experiments/ds1_controlled_knn_ablation/result/`](experiments/ds1_controlled_knn_ablation/result/) | Separate folders for the future verified KNN-off and KNN-on training results |

## Controlled DS1 experiment

Two runs are planned: No-KNN and KNN with `k=5`, each 300 epochs and 200 steps per epoch, seed 1.
The two configurations were verified to differ only in `ENV.NETWORK.KNN.ENABLED`.
The runs use common model initialization and evaluation settings.
See the experiment's README for setup and execution details.

The `legacy/` directory represents the **previous MAIN repository snapshot**.
It is not proof that this snapshot is the exact source revision used during the first historical No-KNN training run.

**Important:** Files were reorganized here. Scripts that relied on old root paths must be run from the new legacy directory or updated. The running vm03 experiment is unaffected by this GitHub reorganization.

Do not add large checkpoint files to Git. Final new results belong under the experiment's `result/` directory.
