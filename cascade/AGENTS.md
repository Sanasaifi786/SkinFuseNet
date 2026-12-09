# MASTER BRIEF — Cascade Paper (Paper 2)

**How to use:** save this file as `AGENTS.md` in the workspace root (replace the short one), or paste it as your first message. Work through the phases in order. At the end of every phase, STOP and report (see "Checkpoint report"). Do not skip ahead. Keep terminal command approval ON; the human reviews anything destructive.

---

## 0. Goal and deadline
Finish a full IEEE paper + experiments + web-app model switcher in about 2 days.
Paper: **Cost-aware cascaded inference for skin lesion classification under cross-device shift.**
Stage 1 = MobileNetV3-Small (+metadata). Stage 2 = frozen DINOv2 + MLP head (+metadata). A **router** decides which images go to Stage 2.
Train on **ISIC 2019**. External test on **PAD-UFES-20** (smartphone). Six shared classes: MEL, NEV, BCC, AK, SCC, BK. Metadata: age, sex, region.
Hypotheses: **H1** cascade ≈ Stage 2 accuracy at a fraction of compute. **H2** confidence routing degrades under shift; conformal/feature-distance degrade less. **H3** availability-aware router (R6) beats R1/R2 when metadata is missing. Report each whichever way it falls.

## 1. Hard rules (never break)
1. **No fabricated or estimated numbers anywhere.** Every number in the paper comes from a saved file in `runs/` or `costs.json`. If missing, leave a TODO.
2. **No leakage.** Splits are lesion-grouped. PAD-UFES-20 is external test only: never used for training, model selection, calibration, router fitting, k selection or τ.
3. Calibration (T*), conformal q̂, kNN bank, R5, R6 and τ are fitted on the **source calibration split only**.
4. Don't change CLI flags or folder layout of existing scripts without telling the human. Fix bugs minimally.
5. If a result contradicts a hypothesis, say so plainly. Never tune things to make H1–H3 come out true.
6. Run seed 0 end-to-end and pass its checks before launching other seeds.
7. Never commit datasets, weights or `cache256/` to git.

## 2. Environment
Windows laptop, **RTX 3050 (4–6 GB VRAM)**. Python 3.10/3.11 preferred (3.12 has caused compatibility issues).
- Keep the project at a short path **outside OneDrive** (e.g. `C:\cascade`).
- Install torch from the official PyTorch index URL (CUDA build), then `pip install torchvision scikit-learn pandas numpy pillow scipy matplotlib fvcore tqdm`.
- DataLoader: `--workers 0` on Windows. If CUDA out-of-memory: `--bs 32`.
- Plug in the charger, set high performance, disable sleep.
- Verify: `python -c "import torch;print(torch.cuda.is_available())"` must print True.

## 3. Files already in the workspace (written, NOT yet run on real data)
| File | What it does |
|---|---|
| `prep_data.py` | harmonize labels, region mapping, grouped 70/10/10/10 split → `source_split_seed{S}.csv`, `external.csv`; prints Table III |
| `preresize.py` | resize all images to 256×256 → `cache256/` |
| `common.py` | datasets, bias-free metadata encoder, Stage1/Stage2 models, field-level masking, 8 mask combos |
| `train_stage1.py` | train Stage 1; dump logits + penultimate features for val/cal/test/ext × 8 mask combos → `runs/seed{S}/stage1[_nometa].npz` |
| `stage2.py` | `extract` DINOv2 CLS features once; `train` head → `runs/seed{S}/stage2_{arch}[_nometa].npz` and `.pt` |
| `paper_fixed.tex` | the full paper; reads `results_macros.tex`, `tables/*.tex`, `figs/*.pdf` |
npz key format: `{split}_{mask}_logits` (and `_phi` for Stage 1), `{split}_y`; split ∈ train(Stage 1 only, mask 111)/val/cal/test/ext; mask ∈ `000`…`111` = (age, sex, region) availability, always multiplied by the sample's true availability. Row order = row order of the CSV filtered to that split.
These scripts were written without access to the real data. **Expect small bugs (column names, paths). Fix them.**

## 4. Phases

### Phase 1 — Data (human downloads, agent verifies)
Human puts: ISIC 2019 training images + `ISIC_2019_Training_GroundTruth.csv` + `ISIC_2019_Training_Metadata.csv`; PAD-UFES-20 `metadata.csv` + all images in one folder. Edit `CONFIG` paths in `prep_data.py`.
Agent: confirm column names match (ISIC meta: `image, age_approx, anatom_site_general, lesion_id, sex`; PAD: `patient_id, lesion_id, age, region, gender (or sex), diagnostic, img_id`). Run `python prep_data.py --seed 0`.
**Acceptance:** no assertion error; Table III printed; ISIC ≈ 24.8k images (DF and VASC removed), PAD = 2298; every class present in every split; no group in two splits; metadata availability printed for both datasets. Report the counts.

### Phase 2 — Resize + DINOv2 features
`python preresize.py` then `python stage2.py extract --arch vits14`. (ViT-B extraction later, Phase 7.)
**Acceptance:** `cache256/` image count = ISIC + PAD rows; `feats_vits14_source.npy` rows = source rows; `feats_vits14_ext.npy` rows = 2298.

### Phase 3 — Seed 0
`python train_stage1.py --seed 0 --workers 0` then `python stage2.py train --arch vits14 --seed 0`.
**Acceptance:** val BAcc rising well above chance (0.167); if best val BAcc < 0.4, something is wrong (labels, normalization, masking) — debug before continuing. Both `.npz` files exist and contain all keys. Report val BAcc of both stages, epochs run, time per epoch.
Quick sanity script (write `sanity.py`): print BAcc of Stage 1 and Stage 2 on source test and external at mask `111`, plus at mask `000`. External should be lower than source; Stage 2 should be ≥ Stage 1 on most metrics. Report, don't "fix", the direction.

### Phase 4 — `measure_cost.py` (write it)
- FLOPs with `fvcore.nn.FlopCountAnalysis` (or `ptflops`) on one 1×3×224×224 input for: Stage 1 (include metadata branch), DINOv2 ViT-S/14 encoder + head, ViT-B/14. State the convention in the report: fvcore counts one multiply-add as one FLOP; use the same convention for both stages.
- Parameters (M) for each.
- **CPU latency**, batch size 1, `torch.set_num_threads(N)` stated, 20 warm-up runs, median of ≥100 runs, `torch.no_grad()`, eval mode. Stage 2 latency = encoder + head. Record CPU model name (`platform` / `wmic cpu get name`), threads, torch version.
- Save `costs.json`: `{s1:{params_m,gflops,ms}, s2_vits:{...}, s2_vitb:{...}, hardware:"..."}`.

### Phase 5 — `routers.py` (write it; the analysis engine)
Inputs: `runs/seed*/` npz files, CSVs, `costs.json`. **No GPU needed.** Process each available seed, then aggregate.

**Per seed:**
1. Load Stage 1 and Stage 2 logits for val/cal/test/ext, masks as needed. ŷ1 = argmax stage1, ŷ2 = argmax stage2.
2. **Temperature T\*** : minimize NLL on `cal_111` Stage 1 logits (scipy, 1-D over log T). p1 = softmax(z1/T\*). Apply the same T\* to ext. (Ablation "no TS": T=1.)
3. **Scores (higher = escalate)**, all fitted on cal only:
   - R1 `1 - max p1`; R2 entropy of p1.
   - R3 APS (non-randomized): sort probs desc; σ_i = cumulative mass up to and including the true class; q̂ = ⌈(n+1)(1-α)⌉/n quantile of σ (α=0.10); set = smallest top-k whose cumulative mass ≥ q̂; score = set size + 1e-3·R1 (tie-break).
   - R4 kNN: L2-normalize Stage 1 phi; bank = `train_111_phi`; score = mean distance to k nearest (sklearn `NearestNeighbors`). Choose k∈{5,10,20,50} by best AUROC for detecting Stage 1 errors on **val**.
   - R5 learned router: small MLP (PyTorch, 2 hidden layers) on [R1, R2, phi]; target g = 1[ŷ2==y ∧ ŷ1≠y] on **cal**; BCE weighted by inverse positive frequency; train with a held-out part of cal for early stopping.
   - R6 availability-aware: logistic regression on [R1, R2, ā, R1·ā, R2·ā] where ā = fraction of available fields for that sample under that mask. Fit on cal stacking all 8 mask combos (using that mask's logits). Target = Stage 1 error. Score = predicted error probability. Use mask-specific logits at evaluation.
   - Controls: **random** (average over 20 random permutations), **oracle** (score = 1[ŷ2==y ∧ ŷ1≠y], random tie-break).
4. **Curves:** for p in linspace(0,1,101): escalate the top-p fraction by score (ties broken by tiny seeded noise); cascade prediction = ŷ2 on escalated else ŷ1; compute balanced accuracy (and macro-F1). Cost = C1 + p·C2 from `costs.json`.
   `A_r` = trapezoid integral over p. `G_r = (A_r − A_rand)/(A_oracle − A_rand)`.
   **Sanity asserts:** p=0 curve value == Stage 1 BAcc; p=1 == Stage 2 BAcc; random G ≈ 0 (|G|<0.05); oracle G == 1; every router curve starts and ends at the same two points.
5. **Metrics:** BAcc, macro-F1, ECE (15 bins, on calibrated p1 for Stage 1), melanoma sensitivity, **AUROC of each score for detecting Stage 1 errors** (R1–R6) on source test and ext, Δ = src − ext.
6. **Prevalence control:** class-balanced resamples (draw with replacement, equal count per class, 50 repeats) of source test and ext; recompute G_r without refitting anything.
7. **Metadata sweep (Fig 2):** at fixed escalation rate 30%, for availability level = number of available fields ∈ {0,1,2,3} (average over the mask combos with that count), report cascade BAcc for R1, R2, R6, R4, random. Use mask-specific logits for both stages.
8. **Ablations (Table VIII, ext, BAcc at 30% escalation and G_R1):** full (ViT-S, meta, TS); ViT-B (`stage2_vitb14.npz`); no meta in Stage 1 (`stage1_nometa.npz`); no meta in Stage 2 (`stage2_vits14_nometa.npz`); no temperature scaling. Skip any config whose files are missing and say so.

**Across seeds:** mean ± std. **95% bootstrap CI** (500 resamples; **patient-level** on ext using `group`; lesion-group level on source) for G_r and AUROC. **Wilcoxon:** note that with 5 seeds the smallest possible two-sided exact p is 0.0625, so it can never reach 0.05; report paired differences with CIs as the main evidence and give the Wilcoxon p only as supplementary, saying this explicitly.

**Outputs (exact names — the paper loads these):**
- `results_macros.tex` with `\newcommand{\rName}{value}`. Escape `%`, `_`, `&`. Macros:
  `rSOneGF rSTwoGF rSOneParams rSTwoParams rHardware rNSeeds rNSrc rNExt rNPat rBAccSrcOne rBAccSrcTwo rBAccExtOne rBAccExtTwo rEscWithin rSaving rBestSrc rBestExt rGainOneSrc rGainOneExt rGainThreeSrc rGainThreeExt rGainFourSrc rGainFourExt rAurocOneSrc rAurocOneExt rAurocFourExt rExtMel rResidual`
  Definitions: BAcc macros = mean BAcc (3 decimals) of each stage alone on source test / ext at mask 111; `rBestSrc/rBestExt` = router with highest mean G on source / ext, written like `R3 (conformal set size)`; `rEscWithin` = smallest escalation rate p (seed-mean curve, best source router) whose BAcc is within 0.01 of Stage 2, written like `34\%`; `rSaving` = 1 − p − C1/C2 as `NN\%`; `rGain*`/`rAuroc*` = mean over seeds, 3 decimals, R1 = confidence, R3 = conformal, R4 = feature distance; `rResidual` = mean Δ(G) over R1–R4 on balanced data divided by the same on full data, as `NN\%` (write `\todo{undefined}` if the denominator ≤ 0.01); `rExtMel` = number of ext melanoma images; `rNPat` = unique ext patients.
- `tables/*.tex` containing **only a `tabular`** (booktabs): `tab_dist` (class counts, both datasets, + total), `tab_stages` (Par., GFLOPs, CPU ms, BAcc src, BAcc ext; rows S1, S2 ViT-S, S2 ViT-B), `tab_fixed` (BAcc at 20% and 40% escalation, src and ext, rows R1–R6, Random, Oracle; mean ± std), `tab_auroc` (R1–R6: source, external, Δ), `tab_gain` (G for R1–R6: src full/balanced, ext full/balanced), `tab_abl`.
- `figs/fig1_tradeoff.pdf` (two panels: source | external; x = expected GFLOPs with a secondary label for escalation %, y = BAcc; R1–R6 + random + oracle + the two single-stage points; shaded ±std), `figs/fig2_metadata.pdf`.
- `results_summary.md`: a plain-text list of every key number, per seed and aggregated, plus a one-paragraph factual statement for each of H1, H2, H3 saying **supported / not supported / mixed**, with the numbers that justify it. Do not soften a negative result.

### Phase 6 — Scale up (background)
```powershell
# PowerShell, per seed S in 1..4
python prep_data.py --seed $S
python train_stage1.py --seed $S --workers 0
python stage2.py train --arch vits14 --seed $S
```
Ablations for each seed (or at least seed 0 — say which in the paper): `train_stage1.py --no_meta`, `stage2.py train --no_meta`, `python stage2.py extract --arch vitb14` once then `stage2.py train --arch vitb14 --seed S`.
Run seeds in the background while Phase 5 is written. Re-run `routers.py` whenever new seeds finish. If time runs out, use fewer seeds and make the paper's `\rNSeeds` say so (the human edits the protocol text accordingly).
Optional speed-up: the human may run seeds on Kaggle (upload `cache256/` and the CSVs as a dataset).

### Phase 7 — Grad-CAM (`gradcam.py`)
Stage 1 Grad-CAM on `model.features[-1]` (final conv block). Choose the best router from `results_summary.md` at 30% escalation. Pick 8 escalated and 8 retained images each from source test and ext (fixed seed, same selection rule for both). Deletion/insertion AUC (probability of the predicted class as the most-salient 0–100% pixels are removed/inserted; blur or mean-fill baseline, ≥ 20 steps), averaged per group. Output `figs/fig3_gradcam.pdf` (2 rows × 4 columns per domain: escalated vs retained) and a small table in `results_summary.md`. Keep claims descriptive.

### Phase 8 — Web app model switcher (existing FastAPI + React site)
1. `export_cascade.py`: from seed 0, save `cascade_config.json` = `{temperature, router: "R1|R3|...", tau, tau_percentile, classes, region_map, age_norm:[55,20], knn_bank_path if R4}`. τ = quantile of the router score on the **source calibration split** at the target escalation rate (e.g. 30%). Copy `runs/seed0/stage1.pt`, `stage2_vits14.pt` to `models/`.
2. Backend: `GET /models` → `[{id,name,description}]`; `POST /predict` multipart (image, optional age, sex, region, `model`). Models: `skinfusenet` (existing) and `cascade`. Cascade path: resize 256 → center-crop 224 → ImageNet normalize → Stage 1 → T\* → router score → if score > τ run DINOv2 (`torch.hub`, cache it) + head. Return `{model,label,probs,stage_used,escalated,router_score,threshold,est_gflops}`. Missing metadata → availability 0. Load models once at startup. Do not set Content-Type manually on the frontend for multipart.
3. Frontend: dropdown "Model" above the upload box; result card with badge "Answered by Stage 1" / "Escalated to Stage 2"; optional age/sex/region fields; disclaimer "decision support only".
**Acceptance:** switching model needs no restart; same image through `cascade` gives the same label as running the scripts offline.

### Phase 9 — Paper
Copy `results_macros.tex`, `tables/`, `figs/` next to `paper_fixed.tex` (rename it `paper.tex` if desired); compile (Overleaf: upload all four). Every red `[TODO]` must be resolved by a human or an agent-drafted sentence **based only on `results_summary.md`**. Remaining human-only items: author names/emails/affiliations, acknowledgment, survival-statistics citation, ISIC dedup description, literature-search claim, reference verification (authors for `retrieval2026` and `calibbias2023`; check every 2026 arXiv entry exists and says what is cited). Update protocol text if seeds/ablations differ from plan. Past tense throughout.

### Phase 10 — Final checks
- Re-run `routers.py` from scratch; numbers in the PDF match `results_summary.md`.
- `README.md` lists exact commands to reproduce.
- Zip: code, `costs.json`, `results_summary.md`, `runs/*/*.npz` summaries (not images or weights if large).

## 5. Checkpoint report (end of every phase, keep it short)
`Phase N done / blocked` · what ran (commands) · key numbers · anything surprising · bugs fixed (file + one line) · what the human must do next. If blocked, give the exact error and your best fix.

## 6. Common problems
- Hangs in DataLoader on Windows → `--workers 0`. CUDA OOM → `--bs 32`, close other apps.
- `lesion_id` is mostly NaN for ISIC → expected (only HAM10000 part has it); those images are their own group.
- PAD gender column may be `gender` or `sex`; region strings upper-case.
- Path too long errors → move project to `C:\cascade`.
- Router curve with many ties (R3) → tie-break already specified; don't remove it.
- If external BAcc is *higher* than source or a router beats the oracle → there is a bug (indexing/order mismatch between npz rows and CSV rows). Check row alignment first.

## 7. Division of work
Human: downloads, edits CONFIG, reviews commands, author info, reference verification, writes the interpretive sentences. Agent: runs and debugs scripts, writes `measure_cost.py`, `routers.py`, `gradcam.py`, `export_cascade.py`, the web app code, and drafts text strictly from saved results.
