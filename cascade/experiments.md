# Cascade v2 Experiment Log

Rule: Every experiment is logged here (including failures). Selection uses **source `val` BAcc** only (`val` ECE as tie-break). External (`PAD-UFES-20`) and source `test` are untouched during tuning.

| ID | Phase | Description / Config | Val BAcc | Val ECE (TS) | Time | Verdict |
|---|---|---|---:|---:|---:|---|
| v1-S1 | Baseline | Stage 1 MobileNetV3-S (224, ep 30, pat 5, lr 1e-4/1e-3, inv-freq CE) | 0.5970 | 0.0310 | 17m35s | Baseline |
| v1-S2 | Baseline | Stage 2 frozen DINOv2 ViT-S/14 + 2-layer MLP (unstd, ep 50, pat 5, lr 1e-3) | 0.5616 | 0.0259 | ~15s | Baseline |
| E2.1-vits | Phase 1 | `vits14` std + cosine + pat 10 sweep (best: `hid=512, dr=0.3, lr=1e-3, wd=1e-2, logit_adj`) | 0.5969 | 0.0331 | 14.1s | +0.0353 over v1-S2 |
| E2.1-vitb | Phase 1 | `vitb14` std + cosine + pat 10 sweep (best: `hid=512, dr=0.3, lr=3e-4, wd=1e-2, ls=0.1, sqrt`) | 0.6230 | 0.0315 | 23.1s | +0.0266 over v1-vitb |
| T1 | Phase 2 | Stage 1 (ep 50, pat 10, warmup 2, bb_lr=3e-4, wd=1e-2, ls=0.1, sqrt, EMA 0.999, clip 1.0) | 0.6237 | 0.0299 | 49.6m | +0.0267 over v1-S1, ECE <= 0.03 |
| E2.2-vits-cp | Phase 1 | `vits14` CLS+mean-patch 224 (best: `hid=512, dr=0.3, lr=1e-3, wd=1e-2, logit_adj`) | 0.5993 | 0.0284 | 2.2m+9s | +0.0024 over E2.1-vits |
| E2.2-vitb-cp | Phase 1 | `vitb14` CLS+mean-patch 224 (best: `hid=512, dr=0.3, lr=3e-4, wd=1e-2, logit_adj`) | 0.6318 | 0.0408 | 3.4m+15s | +0.0088 over E2.1-vitb |
| E2.2-vits-l4 | Phase 1 | `vits14` last-4 CLS 224 (best: `hid=512, dr=0.3, lr=3e-4, wd=1e-2, logit_adj`) | 0.6265 | 0.0201 | 2.1m+21s | +0.0296 over E2.1-vits |
| E2.2-vitb-l4 | Phase 1 | `vitb14` last-4 CLS 224 (best: `hid=512, dr=0.3, lr=3e-4, wd=1e-2, logit_adj`) | 0.6420 | 0.0329 | 4.0m+24s | +0.0190 over E2.1-vitb |
| E2.3-vits-336 | Phase 1 | `vits14` last-4 CLS 336px (best: `hid=512, dr=0.3, lr=3e-4, wd=1e-2, logit_adj`) | 0.6130 | 0.0352 | 4.6m+15s | Worse than 224 (cache256 limit) |
| E2.3-vitb-336 | Phase 1 | `vitb14` last-4 CLS 336px (best: `hid=512, dr=0.3, lr=3e-4, wd=1e-2, logit_adj`) | 0.6357 | 0.0333 | 7.9m+22s | Worse than 224 (cache256 limit) |
| E2.6-vits-ft | Phase 1 | `vits14` partial FT last 4 blocks (`bs=32, ep=10, lr=1e-5/3e-4, logit_adj`) | 0.6319 | 0.0260 | 36.7m | +0.0054 over frozen `vits14_last4`; Gate G1 (`>= T1+0.02`) not met |
| E2.2-vits-l4p | Phase 1 | `vits14` last-4 CLS + mean-patch (1920-d, `dr=0.5, lr=3e-4, logit_adj`) | 0.6325 | 0.0370 | ~35s | Best frozen ViT-S/14 (beats E2.6 FT, keeps 6.14 GF) |
| E2.2-vitb-l4p | Phase 1 | `vitb14` last-4 CLS + mean-patch (3840-d, `dr=0.5, lr=3e-4, logit_adj`) | 0.6328 | 0.0299 | ~50s | Slightly below `vitb14_last4` (0.6420) |
| T3 | Phase 2 | Stage 1 `T1` + `aug=strong` (scale 0.5-1, jitter 0.3, blur, erasing 0.25) | 0.6024 | -- | 53m+ (aborted) | Aborted (time / worse than T1 `0.6237` at ep 19) |
| F-S0-nometa | Phase 4 | Stage 1 `--no_meta` seed 0 (v2 locked recipe) | 0.5676 | -- | 44.0m | -0.0561 vs S0 full |
| F-S1 | Phase 4 | Seed 1: Stage 1 / Stage 2 `vits14` / `vitb14` / `vits14_nometa` | 0.5610 / 0.6070 / 0.6199 / 0.6012 | -- | 34.0m | S2 beats S1 (+0.0460) |
| F-S2 | Phase 4 | Seed 2: Stage 1 / Stage 2 `vits14` / `vitb14` / `vits14_nometa` | 0.5893 / 0.6360 / 0.6529 / 0.6179 | -- | 36.7m | S2 beats S1 (+0.0467) |
