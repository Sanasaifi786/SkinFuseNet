# Cascade Results Summary (3 seed(s): [0, 1, 2])

## Hardware & Compute Costs
- Hardware: 12th Gen Intel(R) Core(TM) i5-12450H | threads=4 | torch=2.14.1+cu130
- FLOP convention: fvcore (1 multiply-add = 1 FLOP)
- Stage 1 (MobileNetV3-S): 1.0089M params, 0.0581 GFLOPs, 10.093 ms
- Stage 2 (DINOv2 ViT-S/14): 23.0807M params, 6.1384 GFLOPs, 70.187 ms
- Stage 2 (DINOv2 ViT-B/14): 88.1944M params, 23.1905 GFLOPs, 178.604 ms

## Per-Seed Key Numbers
- Seed 0 (T*=0.772, q_hat=0.968, k=50): Src S1 BAcc=0.6303 MF1=0.6079 ECE=0.0205 MEL=0.5541 | Src S2 BAcc=0.5838 MF1=0.5444 ECE=0.0729 MEL=0.5872
  Ext S1 BAcc=0.4070 MF1=0.2886 ECE=0.3227 MEL=0.3654 | Ext S2 BAcc=0.3505 MF1=0.3033 ECE=0.3087 MEL=0.1538
  G_src: R1=0.074, R2=0.039, R3=0.047, R4=0.016, R5=-0.155, R6=0.084
  G_ext: R1=0.133, R2=0.184, R3=0.199, R4=0.158, R5=-0.043, R6=0.129
  AUROC_src: R1=0.741, R2=0.729, R3=0.677, R4=0.688, R5=0.750, R6=0.744
  AUROC_ext: R1=0.641, R2=0.653, R3=0.645, R4=0.595, R5=0.543, R6=0.640
- Seed 1 (T*=0.813, q_hat=0.970, k=10): Src S1 BAcc=0.5644 MF1=0.5631 ECE=0.0438 MEL=0.5796 | Src S2 BAcc=0.5504 MF1=0.5186 ECE=0.0596 MEL=0.6460
  Ext S1 BAcc=0.3957 MF1=0.2793 ECE=0.3063 MEL=0.5000 | Ext S2 BAcc=0.3222 MF1=0.2640 ECE=0.3019 MEL=0.1731
  G_src: R1=0.301, R2=0.294, R3=0.269, R4=0.136, R5=0.153, R6=0.283
  G_ext: R1=0.032, R2=0.074, R3=0.018, R4=0.066, R5=-0.118, R6=0.014
  AUROC_src: R1=0.754, R2=0.740, R3=0.669, R4=0.739, R5=0.756, R6=0.759
  AUROC_ext: R1=0.641, R2=0.646, R3=0.626, R4=0.521, R5=0.559, R6=0.637
- Seed 2 (T*=0.853, q_hat=0.961, k=50): Src S1 BAcc=0.5645 MF1=0.5605 ECE=0.0367 MEL=0.6071 | Src S2 BAcc=0.6181 MF1=0.5531 ECE=0.0422 MEL=0.5695
  Ext S1 BAcc=0.3424 MF1=0.2637 ECE=0.3318 MEL=0.2500 | Ext S2 BAcc=0.3256 MF1=0.2799 ECE=0.2843 MEL=0.0577
  G_src: R1=0.244, R2=0.216, R3=0.130, R4=0.187, R5=0.232, R6=0.248
  G_ext: R1=0.174, R2=0.185, R3=0.104, R4=0.054, R5=0.155, R6=0.168
  AUROC_src: R1=0.748, R2=0.734, R3=0.677, R4=0.716, R5=0.733, R6=0.751
  AUROC_ext: R1=0.609, R2=0.612, R3=0.596, R4=0.479, R5=0.589, R6=0.609

## Aggregated Metrics (Mean +/- Std) & 95% Bootstrap CIs (500 resamples)
- Source Test S1: BAcc=0.5864±0.0380, MF1=0.5772±0.0267, ECE=0.0337±0.0120, MEL_sens=0.5803±0.0265
- Source Test S2: BAcc=0.5841±0.0338, MF1=0.5387±0.0180, ECE=0.0582±0.0154, MEL_sens=0.6009±0.0400
- External (PAD-UFES-20) S1: BAcc=0.3817±0.0345, MF1=0.2772±0.0126, ECE=0.3203±0.0129, MEL_sens=0.3718±0.1251
- External (PAD-UFES-20) S2: BAcc=0.3328±0.0154, MF1=0.2824±0.0198, ECE=0.2983±0.0126, MEL_sens=0.1282±0.0618
- R1: G_src=0.206±0.118 (95% CI [0.067, 0.305]), G_ext=0.113±0.073 (95% CI [0.009, 0.227]), AUROC_src=0.747 (CI [0.729, 0.765]), AUROC_ext=0.630 (CI [0.614, 0.649])
- R2: G_src=0.183±0.131 (95% CI [0.042, 0.282]), G_ext=0.147±0.063 (95% CI [0.041, 0.258]), AUROC_src=0.735 (CI [0.716, 0.753]), AUROC_ext=0.637 (CI [0.621, 0.655])
- R3: G_src=0.149±0.112 (95% CI [-0.002, 0.262]), G_ext=0.107±0.090 (95% CI [0.005, 0.217]), AUROC_src=0.675 (CI [0.655, 0.694]), AUROC_ext=0.622 (CI [0.607, 0.640])
- R4: G_src=0.113±0.088 (95% CI [-0.043, 0.214]), G_ext=0.093±0.057 (95% CI [-0.022, 0.233]), AUROC_src=0.714 (CI [0.700, 0.730]), AUROC_ext=0.532 (CI [0.512, 0.550])
- R5: G_src=0.076±0.205 (95% CI [-0.100, 0.166]), G_ext=-0.002±0.141 (95% CI [-0.144, 0.117]), AUROC_src=0.746 (CI [0.732, 0.762]), AUROC_ext=0.564 (CI [0.542, 0.584])
- R6: G_src=0.205±0.106 (95% CI [0.065, 0.299]), G_ext=0.104±0.080 (95% CI [-0.004, 0.217]), AUROC_src=0.751 (CI [0.733, 0.768]), AUROC_ext=0.629 (CI [0.612, 0.647])
- Prevalence residual degradation: 61% (0.0290 / 0.0477)
- Best source router: R1 (confidence), within 0.01 of S2 at p=0.00 (saving=99.05%)
- Best external router: R2 (entropy)

## Stage Gap, Oracle Headroom & Matched Compute
- Source Test: S2-S1=-0.0023±0.0510, Oracle=0.7275±0.0360, Headroom=+0.1232±0.0075 | Matched compute (R1): @25%C2 (p=0.241)=0.6110, @50%C2 (p=0.491)=0.6018
- External (PAD-UFES-20): S2-S1=-0.0489±0.0291, Oracle=0.5076±0.0425, Headroom=+0.1259±0.0132 | Matched compute (R2): @25%C2 (p=0.241)=0.3827, @50%C2 (p=0.491)=0.3797

## Paired Router Comparisons (Supplementary Wilcoxon)
Note: With N=3 seeds, the smallest possible two-sided exact Wilcoxon p-value is 2*(0.5^3)=0.2500 (with N=5, p>=0.0625, so it cannot reach 0.05; paired differences and CIs are primary).
- test G(R3) - G(R1): mean=-0.0577±0.0486, exact Wilcoxon p=0.2500
- ext G(R4) - G(R1): mean=-0.0204±0.0863, exact Wilcoxon p=1.0000
- ext G(R3) - G(R1): mean=-0.0061±0.0687, exact Wilcoxon p=0.7500
- ext G(R6) - G(R1): mean=-0.0094±0.0082, exact Wilcoxon p=0.2500

## Metadata Sweep at 30% Escalation (BAcc across 0/1/2/3 fields)
- Source R1: 0/3=0.5849, 1/3=0.5929, 2/3=0.6002, 3/3=0.6110
- Source R2: 0/3=0.5806, 1/3=0.5860, 2/3=0.5931, 3/3=0.6022
- Source R6: 0/3=0.5836, 1/3=0.5930, 2/3=0.6017, 3/3=0.6105
- Source R4: 0/3=0.5778, 1/3=0.5830, 2/3=0.5912, 3/3=0.5980
- Source Random: 0/3=0.5685, 1/3=0.5724, 2/3=0.5790, 3/3=0.5881
- External R1: 0/3=0.3515, 1/3=0.3582, 2/3=0.3669, 3/3=0.3753
- External R2: 0/3=0.3504, 1/3=0.3590, 2/3=0.3697, 3/3=0.3810
- External R6: 0/3=0.3509, 1/3=0.3558, 2/3=0.3634, 3/3=0.3733
- External R4: 0/3=0.3406, 1/3=0.3538, 2/3=0.3658, 3/3=0.3795
- External Random: 0/3=0.3357, 1/3=0.3471, 2/3=0.3577, 3/3=0.3688

## Ablations (External 30% Escalation BAcc, G_R1)
- Full (ViT-S, meta, TS) (n=3/3 seeds): Ext BAcc@30%=0.3753, G_R1=0.113
- No meta (Stage 1) (n=1/3 seeds): Ext BAcc@30%=0.3625, G_R1=0.042
- No meta (Stage 2) (n=3/3 seeds): Ext BAcc@30%=0.3732, G_R1=0.160
- No temperature scaling (n=3/3 seeds): Ext BAcc@30%=0.3766, G_R1=0.121
- ViT-B encoder (n=3/3 seeds): Ext BAcc@30%=0.3769, G_R1=0.172

## Hypothesis Checks
- **H1 (mixed / caveat):** On source test, Stage 1 achieved BAcc 0.586 vs Stage 2 (frozen DINOv2 ViT-S/14) 0.584; best source router R1 (confidence) reached within 0.01 of Stage 2 at p=0% escalation (compute saving 99%), with G_src=0.206 (R1=0.206, R3=0.149, R4=0.113).
- **H2 (not supported):** R1 error-detection AUROC shifted from 0.747 (source) to 0.630 (external), while R4 shifted from 0.714 to 0.532. External normalized gains were R1=0.113, R3=0.107, R4=0.093 (best external router: R2 (entropy)).
- **H3 (not supported):** At 0/3 available metadata fields (30% escalation), R6 achieved BAcc 0.5836 (source) and 0.3509 (external), compared with R1 (0.5849 / 0.3515) and R2 (0.5806 / 0.3504).

## Grad-CAM Deletion / Insertion AUC (seed 0, R2 @ 30% cal threshold)
| Domain | Group | N | Deletion AUC (lower better) | Insertion AUC (higher better) |
|---|---|---:|---:|---:|
| Source | Escalated | 8 | 0.1879 ± 0.1602 | 0.4646 ± 0.1732 |
| Source | Retained | 8 | 0.6963 ± 0.2666 | 0.7951 ± 0.2040 |
| External | Escalated | 8 | 0.3124 ± 0.1747 | 0.4768 ± 0.1058 |
| External | Retained | 8 | 0.3419 ± 0.2609 | 0.6216 ± 0.1679 |
