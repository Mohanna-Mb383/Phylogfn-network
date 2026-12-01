# Numerical report: the historical ~2.1×10⁸ TB loss, and the protections used in both arms

## 1. What the November DS1 KNN run shows (from `reference/november_history.pkl`)

| epoch | T | TB loss (mean) | log Z | mean sampled log score | mean R | MLL |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 16.0 | 845 | −641 | −8 207 | 0.00 | −7 831.6 |
| 149 | 4.83 | 16.9 | −1 618 | −6 937 | 0.01 | −7 144.9 |
| 199 | 1.08 | 267 | −6 498 | −6 710 | 1.93 | −7 047.7 |
| 200 | **1.00** | 670 | −6 966 | −6 711 | 1.95 | −7 045.5 |
| 202 | 1.00 | 509 | −6 961 | −6 708 | 2.00 | −7 048.9 |
| 203 | 1.00 | 3.05×10⁵ | −7 506 | −7 971 | 1.99 | −7 090.8 |
| 205 | 1.00 | 1.36×10⁸ | −10 970 | −6 748 | 1.99 | −7 048.0 |
| 211 | 1.00 | 2.74×10⁸ | −12 854 | −35 377 | 2.00 | −7 066.5 |
| 224 | 1.00 | 1.66×10⁵ | −7 328 | −6 677 | 2.00 | −7 084.3 |
| 225 | 1.00 | 2.40×10⁸ | −8 914 | −32 379 | 1.61 | −7 081.2 |
| 250 | 1.00 | 2.17×10⁸ | −20 374 | −32 826 | 1.21 | −7 089.5 |
| 299 | 1.00 | 2.10×10⁸ | −20 814 | −36 169 | 0.20 | −7 154.6 |

0 updates were rejected at any epoch. Every loss was finite.

## 2. Why the loss is ≈2.1×10⁸: arithmetic, not an overflow

TB loss = mean over trajectories of (log Z + Σ log P_F − Σ log P_B − log R)².

From epoch 225 onwards, most training samples have log R ≈ −3.6×10⁴ (catastrophic likelihoods), while log Z ≈ −2.1×10⁴. So each residual is ~1.4–1.5×10⁴, and its square is ~2×10⁸. Nothing is NaN or inf. The optimiser is working on a valid but enormous objective, and every update is "accepted". This is why the update monitor never fired.

## 3. Why the per-epoch MLL hardly moves

The MLL is an importance-weighted log-sum-exp over 1 024 samples. It is dominated by the few good samples (log score ≈ −6 700), so a large mass of catastrophic samples barely moves it (−7 048 → −7 155).

**Consequence for this study:** the MLL alone cannot detect this failure. The new runs therefore also record:
- the sampled log score;
- the at-bound fraction;
- the largest Gaussian scale;
- loss max/median;
- Pearson r on a fixed common set.

The report counts "divergent epochs" (loss > 10⁶ or mean sampled log score < −10⁴).

## 4. Timing (observation)

- Temperature annealing reaches T = 1.0 exactly at epoch 200.
- The COSINE_WITH_RESTART scheduler (T₀ = 10) also restarts at epochs 200, 210, 220, …, returning to LR_MAX.
- The first burst is at 203. The bursts at 205/211 and the permanent collapse at 225 follow restarts.

## 5. Mechanism: hypothesis, not yet confirmed

The edge and reticulation heads are Gaussian mixtures over log branch length. Two properties of the code (unchanged, present in both arms, flagged in AUDIT.md) make a failure like this possible:

**(a) Capped scale.** Each component's log-scale is clamped at `LOG_SCALE_MAX` (= 20, historical). When the clamp is active:
- the gradient through it is zero;
- a component can sit at σ = e²⁰ with no restoring force.

**(b) Clipped samples, unclipped density.** Samples are clipped to the box [−10, 0] in log space, but their log-probability is the unclipped density. A very wide component therefore puts many samples exactly on the bound. That gives branch lengths of e⁻¹⁰ or 1, which have catastrophic likelihoods, and their recorded log P_F is not the probability of the clipped value.

**Test.** `tools/diagnose_november_divergence.py` (`vm03/70_diagnose_november.sh`) reads the November checkpoints 195–235 read-only. Per checkpoint it measures:
- the at-bound fraction;
- the largest sampled scale;
- the sampled log-score distribution;
- the TB residual.

If the at-bound fraction and σ_max jump at 203/211/225 together with the log scores, the hypothesis is supported. If they don't, it is rejected and the explanation in this section must be withdrawn. **The vm03 run of this tool is still pending.**

## 6. Protections and how they are applied

| Protection | Arms | Changes the historical experiment? |
|---|---|---|
| Non-finite loss / grad guard (UpdateMonitor: reject, roll back, stop after 50 consecutive or > 25 % of an epoch) | both, identical | no (Nov. had 0 rejections) |
| Gradient clipping 10 (historical GRAD_CLIP) | both | no |
| `LOG_SCALE_MAX` made configurable (default 20 = historical) | both, same value | no at 20 |
| New diagnostics (head stats, common-set Pearson, loss max/median) | both | no (read-only; tested bit-identical) |
| Checkpoint/resume with RNG state | both | no (resume is bit-identical, tested) |

**Not changed (on purpose).** The clipped-sample/unclipped-density mismatch is left as is. Fixing it would change the model family and thus the scientific experiment. It is identical in both arms, and it is documented.

**Open decision.** Lowering `LOG_SCALE_MAX` (e.g. to 5) for **both** arms would likely prevent the collapse, but it is a modelling change. It should only be made if the November probe supports the mechanism above. If made, both configs must be regenerated with `make_configs.py --log-scale-max <v>`; the equality proof then still holds.
