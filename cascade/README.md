# Cost-Aware Cascaded Inference for Skin Lesion Classification (v2)

Reproducible pipeline, diagnostics, hyperparameter search logs, web-app integration, and IEEE manuscript for **Stage 1 (MobileNetV3-Small + gated metadata)** -> **router** -> **Stage 2 (frozen DINOv2 ViT-S/14 last-4 CLS + patch mean + MLP head)** trained on **ISIC 2019** and externally evaluated on **PAD-UFES-20**.

---

## 1. Environment & Storage Layout
- **Python / CUDA:** Python `3.12.7`, `torch 2.14.1+cu130`, `torchvision 0.29.1+cu130`, `fvcore 0.1.5.post20221221`, `scikit-learn 1.9.1`, `pandas 3.1.1`, `numpy 2.5.5`, `pillow 13.0.0`, `scipy 1.18.1`, `matplotlib 3.11.2`, `tqdm 4.70.1`, `grad-cam 1.5.7`.
- **Hardware verified:** GPU `NVIDIA GeForce RTX 3050 Laptop GPU` (4096 MiB, `torch.cuda.is_available() == True`); CPU `12th Gen Intel(R) Core(TM) i5-12450H` (`threads=4`, batch size 1).
- **OneDrive & Git exclusion:** Raw datasets, `cache256/`, and `feats/` are stored outside OneDrive in `C:/Users/samee/Downloads/cascade_data/`. `cascade/.gitignore` excludes `data/`, `cache256/`, `*.npy`, `*.npz`, `*.pt`, `*.pth`, `*.zip`, `source_split_seed*.csv`, and `external.csv`.

---

## 2. Final Locked Configuration (`final_config.json`, v2)
- **Seeds:** `N = 3` (`[0, 1, 2]`, reduced from 5 to 3 to fit the 6-hour single-GPU compute budget; Stage 1 `--no_meta` ablation evaluated on seed `0`; all other ablations across all `3` seeds).
- **Stage 1 (`train_stage1.py`):** MobileNetV3-Small (`224x224`, `1.0089M` params, `0.0581` GFLOPs, `10.093` ms), AdamW (`backbone_lr=3e-4`, `head_lr=1e-3`, `wd=1e-2`), 50 epochs max with 2-epoch warmup + cosine schedule, patience `10`, `sqrt`-inverse class weights, `label_smoothing=0.1`, `EMA=0.999`, `grad_clip=1.0`, `bs=64`.
- **Stage 2 (`stage2.py`):** Frozen DINOv2 `ViT-S/14` (`224x224`, single forward pass `last4_patch` = concatenated last-4 CLS tokens + final mean-pooled patch tokens, `1,920-d`; `23.0807M` params, `6.1384` GFLOPs, `70.187` ms), train-split standardized features (`std_feat`), 2-layer MLP (`hidden=512`, `dropout=0.5`), `lr=3e-4`, `wd=1e-2`, `bs=256`, `epochs=100` cosine / patience `10`, logit-adjusted CE (`logit_adj`).
- **Stage 2 ablation (`ViT-B/14`):** Frozen DINOv2 `ViT-B/14` `last4` CLS (`3,072-d`; `88.1944M` params, `23.1905` GFLOPs, `178.604` ms), `hidden=512`, `dropout=0.3`, `lr=3e-4`, `wd=1e-2`, `logit_adj`, `std_feat`.

---

## 3. Verification & Status Checklist
- **v1 Frozen Snapshot:** `results_v1/` (`results_summary.md`, `results_macros.tex`, `tables/`, `figs/`, `costs.json`, `cascade_config.json`, `runs_v1/`) + `git tag v1-results`.
- **Diagnostics & Search Logs:** `diagnose.py` (source-only sanity/linear-probe checks), `stage2_exp.py` (`E2.1–E2.6`), `experiments.md`, `protocol_changes.md`, `v1_vs_v2.md`, `paper_edits.md`.
- **Analysis (`routers.py`):** 3 seeds `[0, 1, 2]`, sanity asserts (`p=0==S1`, `p=1==S2`, `|G_rand|<0.05`, `G_oracle==1`) passed; Stage gap, oracle headroom, and matched-compute (`25% / 50% C2`) printed and saved; `results_macros.tex` (28 macros), `tables/tab_*.tex` (6 tables), `figs/fig1_tradeoff.pdf`, `figs/fig2_metadata.pdf`, `results_summary.md`.
- **Grad-CAM (`gradcam.py`):** `figs/fig3_gradcam.pdf` (`seed 0`, `R2` @ 30% calibration threshold) + deletion/insertion table appended to `results_summary.md`.
- **Web App (`export_cascade.py` + `../backend` + `../frontend`):** Exported `cascade_config.json` (`R2`, `tau=1.049196`, `T*=0.771692`, `last4_patch` `1920-d`) + `models/`; verified live `uvicorn` (`GET /models`, `POST /predict` for `skinfusenet` and `cascade` with/without metadata), live `vite` frontend (`HTTP 200`), and 5/5 Stage 2 escalated offline parity (`match=True`).
- **Paper (`paper_fixed.tex`):** Updated with all 4 author blocks, Case C v2 text, Table II config, and Overleaf zip `C:\Users\samee\Downloads\cascade_overleaf.zip`. Remaining human-only `[TODO]`s: Ridam's surname (line 57), survival citation (line 95), systematic search claim (line 101), ISIC dedup note (line 245), acknowledgment (line 405), and `retrieval2026`/`calibbias2023` author verification (lines 471, 474).

---

## 4. Verified Headline Results (`v2`, `N = 3` Seeds)
- **Standalone Stages (`Source Test`):** `S1 BAcc = 0.5864 ± 0.0380` (`MF1 = 0.5772`, `ECE = 0.0337`, `MEL_sens = 0.5803`) vs `S2 BAcc = 0.5841 ± 0.0338` (`MF1 = 0.5387`, `ECE = 0.0582`, `MEL_sens = 0.6009`).
- **Standalone Stages (`External PAD-UFES-20`):** `S1 BAcc = 0.3817 ± 0.0345` (`MEL_sens = 0.3718`) vs `S2 BAcc = 0.3328 ± 0.0154` (`MEL_sens = 0.1282`).
- **Complementarity & Matched Compute:** Source `S2 - S1 = -0.0023 ± 0.0510`, `Oracle = 0.7275 ± 0.0360` (`Headroom = +0.1232 ± 0.0075`), `R1 @ 25% C2 (p = 0.241) = 0.6110`, `@ 50% C2 (p = 0.491) = 0.6018`. External `S2 - S1 = -0.0489 ± 0.0291`, `Oracle = 0.5076 ± 0.0425` (`Headroom = +0.1259 ± 0.0132`).
- **Routing (`G_src` / `G_ext` / `AUROC_src` / `AUROC_ext`):** `R1 (confidence)` = `0.206` / `0.113` / `0.747` / `0.630`; `R2 (entropy)` = `0.183` / `0.147` / `0.735` / `0.637`; `R3 (conformal)` = `0.149` / `0.107` / `0.675` / `0.622`; `R4 (kNN)` = `0.113` / `0.093` / `0.714` / `0.532`; `R6 (meta-aware)` = `0.205` / `0.104` / `0.751` / `0.629`.
- **Metadata Residual Degradation:** `61%` (`0.0290 / 0.0477`).

---

## 5. Exact v2 Reproduction Commands (from `cascade/`)

```powershell
# Phase 0: Diagnostics (source train/val/cal only)
python diagnose.py

# Phase 2 & 3: Extract locked Stage 2 features & profile costs
python stage2.py extract --arch vits14 --feat_mode last4_patch
python stage2.py extract --arch vitb14 --feat_mode last4
python measure_cost.py

# Phase 4: Final 3 seeds + ablations (Windows: --workers 0)
foreach ($S in 0..2) {
  python prep_data.py --seed $S
  python train_stage1.py --seed $S --workers 0 --epochs 50 --patience 10 --warmup 2 --backbone_lr 3e-4 --head_lr 1e-3 --wd 1e-2 --label_smoothing 0.1 --weight_mode sqrt --ema_decay 0.999 --grad_clip 1.0
  python stage2.py train --arch vits14 --seed $S --feat_mode last4_patch --hidden 512 --dropout 0.5 --lr 3e-4 --wd 1e-2 --loss_mode logit_adj --std_feat --epochs 100 --patience 10 --bs 256
  python stage2.py train --arch vits14 --seed $S --no_meta --feat_mode last4_patch --hidden 512 --dropout 0.5 --lr 3e-4 --wd 1e-2 --loss_mode logit_adj --std_feat --epochs 100 --patience 10 --bs 256
  python stage2.py train --arch vitb14 --seed $S --feat_mode last4 --hidden 512 --dropout 0.3 --lr 3e-4 --wd 1e-2 --loss_mode logit_adj --std_feat --epochs 100 --patience 10 --bs 256
}
python train_stage1.py --seed 0 --workers 0 --no_meta --epochs 50 --patience 10 --warmup 2 --backbone_lr 3e-4 --head_lr 1e-3 --wd 1e-2 --label_smoothing 0.1 --weight_mode sqrt --ema_decay 0.999 --grad_clip 1.0

# Phase 5: Regenerate analysis, Grad-CAM, and web app export
python routers.py
python gradcam.py --seed 0 --router auto
python export_cascade.py --seed 0 --router auto --esc 0.30
```
