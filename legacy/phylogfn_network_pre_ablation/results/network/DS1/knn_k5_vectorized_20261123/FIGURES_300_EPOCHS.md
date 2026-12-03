# DS1 KNN k=5: baseline-style figures

Source: November 23 free-GPU 300-epoch run, history.pkl.
Recorded epochs: 0-299.
Final R histogram: [831, 183, 10].
Final MLL: -7154.572266. Final Pearson: 0.783003.
Final optimizer step: 60000.

Generated figures:
- `figures/DS1_KNN_MLL_300ep.png`
- `figures/DS1_KNN_Pearson_300ep.png`
- `figures/DS1_KNN_mean_R_over_epochs_300ep.png`
- `figures/DS1_KNN_logZ_curve_300ep.png`
- `figures/DS1_KNN_loss_curve_300ep.png`
- `figures/DS1_KNN_sampled_log_score_300ep.png`
- `figures/DS1_KNN_MLL_last100_epochs.png`
- `figures/DS1_KNN_Pearson_last100_epochs.png`
- `figures/DS1_KNN_R_distribution_300ep.png`
- `figures/DS1_KNN_R_over_epochs_300ep.png`
- `figures/DS1_KNN_training_diagnostics_300ep.png`

Not generated: repeated final MLL estimates (independent evaluations needed), and network drawings (sampled network structures needed).
This is not a controlled isolated KNN ablation.
