# Protocol Changes Log (v1 -> v2)

Tracks every deviation from the original `paper_fixed.tex` / Table II / Section IV-B protocol so the Methods and Table II can be updated truthfully.

## Summary of Hyperparameter Search
- A limited hyperparameter and representation search was conducted strictly on **source validation** (`seed 0`, `experiments.md`); `source test` and `PAD-UFES-20` were never accessed during tuning.

## Stage 1 Changes (`v1 -> v2`)
- **Epochs & early stopping:** `30` epochs / patience `5` -> `50` epochs max / `2`-epoch linear warmup + cosine decay / patience `10`.
- **Optimizer & regularization:** backbone `lr` `1e-4` -> `3e-4`, `weight_decay` `1e-4` -> `1e-2`, `label_smoothing` `0.0` -> `0.1`, gradient clipping `1.0`.
- **Class imbalance weighting:** inverse-frequency weights -> square-root inverse-frequency weights (`sqrt`).
- **Evaluation weights:** added exponential moving average (`EMA decay = 0.999`) for validation selection and inference.
- **Unchanged:** MobileNetV3-Small backbone, `224x224` input, `v1` training augmentations, `bs=64`, gated bias-free metadata branch, field masking `r ~ U(0,1)`.

## Stage 2 Changes (`v1 -> v2`)
- **Frozen representation (`ViT-S/14`):** single final CLS token (`384-d`) -> concatenated CLS tokens of the last 4 transformer blocks + mean-pooled patch tokens of the final block (`1920-d`), extracted in a single forward pass at `224x224` (`get_intermediate_layers(n=4, return_class_token=True, norm=True)`).
- **Ablation (`ViT-B/14`):** single CLS (`768-d`) -> last-4 CLS tokens (`3072-d`).
- **Head & optimization:** added train-split feature standardization (`std_feat=True`), hidden dim `256` -> `512`, dropout `0.3` -> `0.5` (`0.3` for ViT-B), `lr=3e-4`, `wd=1e-2`, `bs=256`, `epochs=100` with cosine schedule & patience `10`, and logit-adjusted cross-entropy (`logit_adj`, adding `log(class_priors)` during training) instead of inverse-frequency weights.
- **Unchanged:** frozen DINOv2 encoders, `224x224` input, bias-free metadata encoder (`64-d`) with `r ~ U(0,1)` masking.

## Seed Count Fallback (Time Budget)
- Stage 1 `T1` took `49.6m` on the 4 GB RTX 3050 laptop GPU (`~30-35m` with vectorized EMA), yielding `N_seeds = 3` (seeds `0, 1, 2`) under the 6-hour wall-clock budget (fallback ladder: `5 -> 3` seeds). Stage 1 `--no_meta` ablation runs on seed `0` only if time permits before minute 315.
