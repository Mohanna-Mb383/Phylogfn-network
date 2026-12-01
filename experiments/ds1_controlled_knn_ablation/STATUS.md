# Status (2026-12-01)

## Done and verified off-cluster

All checks below ran on CPU with torch 2.5.1, in a sandbox that cannot reach vm03.

- **Canonical source.** Seven files changed vs the November snapshot (`reports/source_diff_vs_november.patch`).
  - In historical mode it is bitwise equivalent to the snapshot, for KNN on and off: rtol 0, actions, log P_F, loss and gradients after an optimiser step.
- **Configs.** 50/50 specification checks pass. The equality proof over 230 resolved keys passes: only `ENV.NETWORK.KNN.ENABLED` differs.
- **Shared initial state.** Params sha256 `4d2d726f…3bc82ad654b9a57da1a6b03a78fdabd97b5af490ae9`. It was regenerated bit-identically in a fresh copy.
- **11 correctness tests pass:**
  - sampling distributions and recorded log P_F in 5 modes;
  - KNN full support;
  - TB residual and gradients;
  - KNN-off neutrality;
  - no extra RNG draws in historical mode;
  - diagnostics are read-only.
- **Real `train_net.py` checks pass:**
  - identical initial parameters in both arms;
  - a run killed after epoch 0 and resumed equals the uninterrupted run (history, checkpoint, final MLLs);
  - resume with a different config is refused;
  - 0 rejected updates.
- **DS1 smoke of both arms through `train_net.py` (CPU, 2 epochs × 2 steps) passes:**
  - identical code, data and init hashes;
  - finite losses;
  - checkpoints, evaluation and final MLL repeats all present.
- **vm03 scripts dry-run end to end:**
  - preflight, setup, tests, launch gates, tmux sequential launch, crash, auto-resume, lock, status and report;
  - CPU only, with sim6 configs for the supervisor test.

## Not done: requires vm03

- GPU smoke (`vm03/30_smoke_gpu.sh`).
- The November checkpoint probe (`vm03/70_diagnose_november.sh`), which tests the divergence hypothesis.
- **The two 300-epoch runs. They have not been started.** No result of the controlled comparison exists yet.

## Decision pending before launch

`LOG_SCALE_MAX` stays at 20 (the historical value) in both arms unless the November probe supports the scale-saturation mechanism. See `docs/NUMERICAL_REPORT.md` §6.
