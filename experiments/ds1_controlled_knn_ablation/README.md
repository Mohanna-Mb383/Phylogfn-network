# DS1 controlled KNN ablation (seed 1, 300 epochs × 200 steps)

This bundle runs two DS1 trainings from scratch with **one** source tree, **one** initial state, **one** evaluation protocol, and configs that provably differ only in `ENV.NETWORK.KNN.ENABLED`:

- `knn_off` — KNN disabled
- `knn_on` — KNN, k = 5

| Path | Contents |
|---|---|
| `source/` | the canonical implementation (November code + audited changes, see `docs/AUDIT.md`) |
| `configs/` | `ds1_shared.yaml`, `ds1_knn_off.yaml`, `ds1_knn_on.yaml`, `init_state.pt`, `common_eval_networks.pkl` |
| `tools/` | config builder + proof, asset builder, figures, report, KNN coverage, November divergence probe, GPU contention |
| `tests/` | `test_ablation.py` (11 tests), `run_train_checks.sh` (real train_net: identical init, crash + resume, refusal), `run_ds1_smoke.sh` |
| `reports/sandbox_tests/` | evidence produced off-cluster (CPU, torch 2.5.1): all tests, DS1 smoke of both arms, historical equivalence |
| `reports/vm03_tests/` | written by `vm03/20_tests.sh` and `30_smoke_gpu.sh`; `40_launch.sh` refuses to start without them |
| `vm03/` | numbered run scripts (below) |
| `docs/` | `AUDIT.md`, `NUMERICAL_REPORT.md`, `REPRODUCIBILITY.md` |
| `reference/` | November code snapshot, config and history, **for audit only** (never mixed into results) |

## On vm03

```bash
cd ~ && unzip ds1_controlled_knn_ablation.zip && cd ds1_controlled_knn_ablation
conda activate phylogfn
bash vm03/00_preflight.sh          # paths, DS1 hash, disk, GPU contention (read-only)
bash vm03/10_setup.sh              # regenerate configs with vm03 paths + proof; check the assets reproduce
bash vm03/20_tests.sh              # CPU: correctness tests, train_net resume checks, historical equivalence, coverage
bash vm03/30_smoke_gpu.sh          # GPU: 2-epoch smoke of both arms
bash vm03/70_diagnose_november.sh  # optional, read-only: probe November checkpoints 195-235 (see NUMERICAL_REPORT §5)
bash vm03/40_launch.sh             # tmux session "ds1_ablation": knn_off then knn_on, auto-resume on crash
bash vm03/50_status.sh             # progress, ETA, divergence indicators
bash vm03/60_report.sh             # figures + report (PARTIAL until both arms are verified at 300 epochs)
```

**Monitoring.**
- Re-attach to the session with `tmux attach -t ds1_ablation`.
- Detach with `Ctrl+b` then `d`.
- Training survives SSH disconnects.
- After a crash or reboot, run `bash vm03/40_launch.sh` again. Each arm resumes after its last completed epoch, and an arm that is already complete is skipped.

**GPU sharing.**
- `40_launch.sh` refuses to start while the GPU is contended, unless you set `ALLOW_CONTENDED=1`.
- Contention does not change results, but timings measured under it are labelled as such.
- The scripts never touch other users' processes.

Expected duration: about 7–8 min per epoch on an uncontended L40S, so ≈ 35–40 h per arm and ≈ 3 days in total. Disk: about 50 MB per checkpoint × 600.
