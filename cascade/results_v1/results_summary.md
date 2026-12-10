# Cascade Results Summary (5 seed(s): [0, 1, 2, 3, 4])

## Hardware & Compute Costs
- Hardware: 12th Gen Intel(R) Core(TM) i5-12450H | threads=4 | torch=2.14.1+cu130
- FLOP convention: fvcore (1 multiply-add = 1 FLOP)
- Stage 1 (MobileNetV3-S): 1.0089M params, 0.0581 GFLOPs, 5.647 ms
- Stage 2 (DINOv2 ViT-S/14): 22.1778M params, 6.1360 GFLOPs, 56.775 ms
- Stage 2 (DINOv2 ViT-B/14): 86.8000M params, 23.1861 GFLOPs, 170.090 ms

## Per-Seed Key Numbers
- Seed 0 (T*=1.245, q_hat=0.985, k=50): Src S1 BAcc=0.5802 MF1=0.5406 ECE=0.0200 MEL=0.5717 | Src S2 BAcc=0.5786 MF1=0.5326 ECE=0.0180 MEL=0.5717
  Ext S1 BAcc=0.4013 MF1=0.2969 ECE=0.2723 MEL=0.6346 | Ext S2 BAcc=0.3388 MF1=0.2550 ECE=0.2553 MEL=0.1731
  G_src: R1=0.180, R2=0.178, R3=0.163, R4=0.006, R5=0.009, R6=0.185
  G_ext: R1=0.167, R2=0.147, R3=0.215, R4=0.299, R5=0.070, R6=0.144
  AUROC_src: R1=0.770, R2=0.775, R3=0.756, R4=0.687, R5=0.722, R6=0.776
  AUROC_ext: R1=0.601, R2=0.584, R3=0.586, R4=0.538, R5=0.669, R6=0.594
- Seed 1 (T*=1.198, q_hat=0.988, k=20): Src S1 BAcc=0.5703 MF1=0.5153 ECE=0.0321 MEL=0.6239 | Src S2 BAcc=0.5464 MF1=0.5100 ECE=0.0501 MEL=0.5863
  Ext S1 BAcc=0.4139 MF1=0.3256 ECE=0.2029 MEL=0.5577 | Ext S2 BAcc=0.3571 MF1=0.2952 ECE=0.2846 MEL=0.0962
  G_src: R1=0.124, R2=0.032, R3=-0.086, R4=-0.050, R5=-0.049, R6=0.079
  G_ext: R1=0.078, R2=0.158, R3=0.272, R4=0.224, R5=0.049, R6=0.119
  AUROC_src: R1=0.787, R2=0.789, R3=0.763, R4=0.708, R5=0.746, R6=0.792
  AUROC_ext: R1=0.582, R2=0.572, R3=0.577, R4=0.532, R5=0.631, R6=0.579
- Seed 2 (T*=1.500, q_hat=0.973, k=50): Src S1 BAcc=0.5779 MF1=0.5217 ECE=0.0277 MEL=0.5497 | Src S2 BAcc=0.5631 MF1=0.5349 ECE=0.0260 MEL=0.5166
  Ext S1 BAcc=0.3747 MF1=0.2920 ECE=0.2381 MEL=0.4231 | Ext S2 BAcc=0.3302 MF1=0.2815 ECE=0.2472 MEL=0.0385
  G_src: R1=0.234, R2=0.194, R3=0.110, R4=0.064, R5=0.015, R6=0.214
  G_ext: R1=0.161, R2=0.134, R3=0.150, R4=0.177, R5=0.106, R6=0.143
  AUROC_src: R1=0.738, R2=0.741, R3=0.722, R4=0.700, R5=0.734, R6=0.744
  AUROC_ext: R1=0.584, R2=0.576, R3=0.564, R4=0.545, R5=0.522, R6=0.580
- Seed 3 (T*=1.154, q_hat=0.986, k=50): Src S1 BAcc=0.5139 MF1=0.4694 ECE=0.0464 MEL=0.5686 | Src S2 BAcc=0.4837 MF1=0.4508 ECE=0.1134 MEL=0.5885
  Ext S1 BAcc=0.3722 MF1=0.2573 ECE=0.3126 MEL=0.5769 | Ext S2 BAcc=0.3495 MF1=0.3021 ECE=0.3848 MEL=0.2692
  G_src: R1=0.012, R2=-0.041, R3=-0.124, R4=-0.070, R5=0.023, R6=-0.018
  G_ext: R1=0.130, R2=0.149, R3=0.225, R4=0.298, R5=0.011, R6=0.140
  AUROC_src: R1=0.753, R2=0.767, R3=0.759, R4=0.676, R5=0.735, R6=0.765
  AUROC_ext: R1=0.563, R2=0.571, R3=0.597, R4=0.542, R5=0.619, R6=0.570
- Seed 4 (T*=1.183, q_hat=0.987, k=50): Src S1 BAcc=0.5814 MF1=0.5691 ECE=0.0241 MEL=0.6726 | Src S2 BAcc=0.5566 MF1=0.5035 ECE=0.0359 MEL=0.6084
  Ext S1 BAcc=0.3902 MF1=0.2671 ECE=0.3365 MEL=0.6538 | Ext S2 BAcc=0.3302 MF1=0.2600 ECE=0.3161 MEL=0.0962
  G_src: R1=0.108, R2=0.037, R3=-0.101, R4=-0.076, R5=0.124, R6=0.102
  G_ext: R1=0.157, R2=0.173, R3=0.287, R4=0.157, R5=0.073, R6=0.157
  AUROC_src: R1=0.772, R2=0.766, R3=0.725, R4=0.683, R5=0.705, R6=0.773
  AUROC_ext: R1=0.588, R2=0.569, R3=0.567, R4=0.521, R5=0.637, R6=0.586

## Aggregated Metrics (Mean +/- Std) & 95% Bootstrap CIs (500 resamples)
- Source Test S1: BAcc=0.5647±0.0288, MF1=0.5232±0.0366, ECE=0.0300±0.0102, MEL_sens=0.5973±0.0503
- Source Test S2: BAcc=0.5457±0.0366, MF1=0.5064±0.0339, ECE=0.0487±0.0381, MEL_sens=0.5743±0.0348
- External (PAD-UFES-20) S1: BAcc=0.3905±0.0177, MF1=0.2878±0.0269, ECE=0.2725±0.0541, MEL_sens=0.5692±0.0908
- External (PAD-UFES-20) S2: BAcc=0.3412±0.0119, MF1=0.2788±0.0208, ECE=0.2976±0.0558, MEL_sens=0.1346±0.0892
- R1: G_src=0.132±0.083 (95% CI [0.043, 0.217]), G_ext=0.139±0.037 (95% CI [0.042, 0.236]), AUROC_src=0.764 (CI [0.753, 0.776]), AUROC_ext=0.584 (CI [0.564, 0.603])
- R2: G_src=0.080±0.102 (95% CI [-0.019, 0.166]), G_ext=0.152±0.014 (95% CI [0.046, 0.260]), AUROC_src=0.767 (CI [0.757, 0.779]), AUROC_ext=0.574 (CI [0.553, 0.596])
- R3: G_src=-0.008±0.134 (95% CI [-0.115, 0.081]), G_ext=0.230±0.054 (95% CI [0.103, 0.363]), AUROC_src=0.745 (CI [0.733, 0.757]), AUROC_ext=0.578 (CI [0.557, 0.602])
- R4: G_src=-0.025±0.059 (95% CI [-0.120, 0.066]), G_ext=0.231±0.066 (95% CI [0.115, 0.346]), AUROC_src=0.691 (CI [0.677, 0.705]), AUROC_ext=0.535 (CI [0.517, 0.557])
- R5: G_src=0.024±0.063 (95% CI [-0.066, 0.105]), G_ext=0.062±0.035 (95% CI [-0.027, 0.153]), AUROC_src=0.728 (CI [0.717, 0.741]), AUROC_ext=0.616 (CI [0.597, 0.633])
- R6: G_src=0.113±0.092 (95% CI [0.016, 0.197]), G_ext=0.141±0.014 (95% CI [0.042, 0.239]), AUROC_src=0.770 (CI [0.760, 0.781]), AUROC_ext=0.582 (CI [0.562, 0.603])
- Prevalence residual degradation: undefined (full mean Delta(G) = -0.1433 <= 0.01)
- Best source router: R1 (confidence), within 0.01 of S2 at p=0.00 (saving=99.05%)
- Best external router: R4 (feature distance)

## Paired Router Comparisons (Supplementary Wilcoxon)
Note: With N=5 seeds, the smallest possible two-sided exact Wilcoxon p-value is 2*(0.5^5)=0.0625 (with N=5, p>=0.0625, so it cannot reach 0.05; paired differences and CIs are primary).
- test G(R3) - G(R1): mean=-0.1391±0.0793, exact Wilcoxon p=0.0625
- ext G(R4) - G(R1): mean=0.0925±0.0783, exact Wilcoxon p=0.1250
- ext G(R3) - G(R1): mean=0.0915±0.0780, exact Wilcoxon p=0.1250
- ext G(R6) - G(R1): mean=0.0020±0.0253, exact Wilcoxon p=1.0000

## Metadata Sweep at 30% Escalation (BAcc across 0/1/2/3 fields)
- Source R1: 0/3=0.5591, 1/3=0.5643, 2/3=0.5720, 3/3=0.5773
- Source R2: 0/3=0.5543, 1/3=0.5577, 2/3=0.5656, 3/3=0.5728
- Source R6: 0/3=0.5559, 1/3=0.5609, 2/3=0.5688, 3/3=0.5753
- Source R4: 0/3=0.5472, 1/3=0.5481, 2/3=0.5530, 3/3=0.5596
- Source Random: 0/3=0.5450, 1/3=0.5482, 2/3=0.5533, 3/3=0.5595
- External R1: 0/3=0.3440, 1/3=0.3625, 2/3=0.3778, 3/3=0.3903
- External R2: 0/3=0.3433, 1/3=0.3626, 2/3=0.3780, 3/3=0.3923
- External R6: 0/3=0.3438, 1/3=0.3656, 2/3=0.3814, 3/3=0.3922
- External R4: 0/3=0.3476, 1/3=0.3676, 2/3=0.3830, 3/3=0.3961
- External Random: 0/3=0.3309, 1/3=0.3474, 2/3=0.3619, 3/3=0.3757

## Ablations (External 30% Escalation BAcc, G_R1)
- Full (ViT-S, meta, TS) (n=5/5 seeds): Ext BAcc@30%=0.3903, G_R1=0.139
- No meta (Stage 1) (n=1/5 seeds): Ext BAcc@30%=0.3564, G_R1=0.091
- No meta (Stage 2) (n=5/5 seeds): Ext BAcc@30%=0.3915, G_R1=0.177
- No temperature scaling (n=5/5 seeds): Ext BAcc@30%=0.3891, G_R1=0.135
- ViT-B encoder (n=5/5 seeds): Ext BAcc@30%=0.3951, G_R1=0.143

## Hypothesis Checks
- **H1 (mixed / caveat):** On source test, Stage 1 achieved BAcc 0.565 vs Stage 2 (frozen DINOv2 ViT-S/14) 0.546; best source router R1 (confidence) reached within 0.01 of Stage 2 at p=0% escalation (compute saving 99%), with G_src=0.132 (R1=0.132, R3=-0.008, R4=-0.025).
- **H2 (supported):** R1 error-detection AUROC shifted from 0.764 (source) to 0.584 (external), while R4 shifted from 0.691 to 0.535. External normalized gains were R1=0.139, R3=0.230, R4=0.231 (best external router: R4 (feature distance)).
- **H3 (not supported):** At 0/3 available metadata fields (30% escalation), R6 achieved BAcc 0.5559 (source) and 0.3438 (external), compared with R1 (0.5591 / 0.3440) and R2 (0.5543 / 0.3433).

## Grad-CAM Deletion / Insertion AUC (seed 0, R4 @ 30% cal threshold)
| Domain | Group | N | Deletion AUC (lower better) | Insertion AUC (higher better) |
|---|---|---:|---:|---:|
| Source | Escalated | 8 | 0.2799 ± 0.0892 | 0.5653 ± 0.1802 |
| Source | Retained | 8 | 0.6981 ± 0.3393 | 0.7365 ± 0.2079 |
| External | Escalated | 8 | 0.3729 ± 0.1721 | 0.5340 ± 0.1775 |
| External | Retained | 8 | 0.3226 ± 0.0894 | 0.5355 ± 0.1688 |
