# v1 vs v2 Results Comparison

Comparison of **v1** (5 seeds `[0..4]`, frozen `results_v1/`) and **v2** (3 seeds `[0, 1, 2]`, locked `final_config.json`).

| Metric | v1 (5 seeds) | v2 (3 seeds) | Delta (v2 - v1) |
|---|---:|---:|---:|
| **Source Test S1 BAcc** | 0.5647 ± 0.0288 | **0.5864 ± 0.0380** | +0.0217 |
| **Source Test S1 MF1** | 0.5232 ± 0.0366 | **0.5772 ± 0.0267** | +0.0540 |
| **Source Test S1 ECE (TS)** | 0.0300 ± 0.0102 | 0.0337 ± 0.0120 | +0.0037 |
| **Source Test S2 (ViT-S) BAcc** | 0.5457 ± 0.0366 | **0.5841 ± 0.0338** | +0.0384 |
| **Source Test S2 (ViT-S) MF1** | 0.5064 ± 0.0339 | **0.5387 ± 0.0180** | +0.0323 |
| **Source Test S2 (ViT-B) BAcc** | 0.538 ± 0.024 | **0.600 ± 0.017** | +0.062 |
| **External S1 BAcc** | **0.3905 ± 0.0177** | 0.3817 ± 0.0345 | -0.0088 |
| **External S1 MEL sens.** | **0.5692 ± 0.0908** | 0.3718 ± 0.1251 | -0.1974 |
| **External S2 (ViT-S) BAcc** | **0.3412 ± 0.0119** | 0.3328 ± 0.0154 | -0.0084 |
| **External S2 (ViT-S) MEL sens.** | **0.1346 ± 0.0892** | 0.1282 ± 0.0618 | -0.0064 |
| **Best Source Router $G_{\text{src}}$** | R1: 0.132 ± 0.083 | **R1: 0.206 ± 0.118** | +0.074 |
| **Best External Router $G_{\text{ext}}$** | R4: 0.231 ± 0.066 | **R2: 0.147 ± 0.063** | -0.084 (best changed R4 -> R2) |
| **R1 AUROC (src -> ext)** | 0.764 -> 0.584 | 0.747 -> **0.630** | -0.017 src / +0.046 ext |
| **R2 AUROC (src -> ext)** | 0.767 -> 0.574 | 0.735 -> **0.637** | -0.032 src / +0.063 ext |
| **R4 AUROC (src -> ext)** | 0.691 -> 0.535 | 0.714 -> 0.532 | +0.023 src / -0.003 ext |
| **Prevalence Residual $\Delta(G)$** | undefined (negative $\Delta$) | **61%** (`0.0290 / 0.0477`) | Now measurable |
| **Oracle Headroom (src / ext)** | -- | **+0.1232 / +0.1259** | > +0.12 stretch target |
| **Compute (S1 / S2 ViT-S GFLOPs)** | 0.0581 / 6.1360 | 0.0581 / 6.1384 | +0.0024 GF (negligible) |

## Key Takeaways
1. **In-distribution improvement:** Both stages improved substantially on source test (`S1 +0.022`, `S2 ViT-S +0.038`, `S2 ViT-B +0.062`), and `R1` reached **`0.6110`** at 25% of `C2` (`p=0.241`), exceeding both standalone stages (`0.586` / `0.584`).
2. **Case framing:** On source validation (`0.623` vs `0.591`), Stage 2 `ViT-S` beat Stage 1, but on source test (`S2 - S1 = -0.0023 ± 0.0510`) and external (`-0.0489 ± 0.0291`), frozen `ViT-S/14` did not dominate fine-tuned Stage 1 (**Case C** framing applies honestly; `ViT-B/14` reached `0.600 ± 0.017` on source test).
3. **Shift routing reversal:** In `v2`, confidence/entropy error-detection AUROC held up better externally (`R2 0.637`, `R1 0.630`) while `R4` dropped to `0.532` and `G_ext = 0.093` (95% CI `[-0.022, 0.233]`), so **H2 is not supported** in `v2`.
4. **External melanoma risk:** Stage 2 external melanoma sensitivity remained very low (`0.128` vs Stage 1 `0.372`), reinforcing the risk of blind escalation under cross-device shift.
