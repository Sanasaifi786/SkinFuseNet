# MASTER BRIEF v2 — Improve the models and finalize (6-hour budget)

Save as `AGENTS.md` (replace v1). Work phase by phase. **Report to the human at every checkpoint (see §12) and at least once per hour.** Keep terminal approval ON.

---

## 0. Situation (from the v1 run, seeds 0–4, all real numbers)
| | Stage 1 MobileNetV3-S | Stage 2 frozen DINOv2 ViT-S/14 |
|---|---|---|
| Source test BAcc (mean of 5 seeds) | 0.565 | 0.546 |
| External (PAD-UFES-20) BAcc | 0.390 | 0.341 |
| External melanoma sensitivity | 0.569 | 0.135 |
| Params / GFLOPs / CPU ms | 1.01M / 0.058 / 5.6 | 22.2M / 6.14 / 56.8 |
Problem: **Stage 2 is not stronger than Stage 1**, so a cascade has nothing to gain, and absolute accuracy is low. Routing gains were small (G ≤ ~0.23 external, ≈0.13 source). Best val BAcc during training: Stage 1 0.597, Stage 2 0.562.
**Goal of this brief:** find out whether the weakness is a bug / poor tuning (fixable) or genuine, fix what is fixable within 6 hours, then regenerate every result and paper input. If it is genuine, stop early and keep the honest negative framing (§11, Case C). **Never** trade honesty for a better-looking number.

## 1. Hard rules
1. **No fabricated or estimated numbers.** All numbers come from saved runs.
2. **Tuning uses SOURCE data only.** Model/hyperparameter selection = source **val** BAcc (ECE as tie-break). Router fitting = source **cal**. Source **test** and **PAD-UFES-20** are touched only by the final runs. **Tuning scripts must not load any external (`ext`) arrays or print external metrics.** Looking at ext during tuning and choosing by it is leakage.
3. **Log every experiment** (even failures) to `experiments.md`: id, config, val BAcc, val ECE, time, verdict. The paper will state that a limited hyperparameter search was done on source validation.
4. **Freeze v1 first** (Phase 0): `git tag v1-results`, copy `results_summary.md`, `results_macros.tex`, `tables/`, `figs/`, `costs.json`, `cascade_config.json` to `results_v1/`. If improvements fail, v1 stays valid.
5. Don't edit working scripts destructively: add CLI flags / new files. Keep old defaults reproducing v1.
6. Every deviation from the paper's protocol (resolution, epochs, features, loss, augmentation, extra stage-2 cost) goes into `protocol_changes.md` so the paper's Methods and Table II can be updated truthfully.
7. If cost changes (resolution, TTA, ViT-B, patch features), re-run `measure_cost.py`; the cost model C(p)=C1+pC2 must use the final architecture.
8. Don't commit data, weights, caches. Time-box everything; obey the stop-loss rules (§10).

## 2. What "good" means — targets and gates
These are **aspirations based on typical literature ranges, not guarantees.** Evaluate on source **val** while tuning.
| Quantity | Minimum to proceed | Target | Stretch |
|---|---|---|---|
| Stage 1 source val BAcc | ≥ 0.65 | 0.68–0.70 | 0.72 |
| Stage 2 source val BAcc | ≥ 0.66 | 0.72 | 0.76 |
| **Stage 2 − Stage 1** (source val BAcc) | **≥ +0.02** | +0.03 to +0.05 | +0.06 |
| Stage 1 val ECE (after TS) | ≤ 0.05 | ≤ 0.03 | – |
| Oracle headroom: `oracle BAcc − max(S1,S2)` at the complementary cases | ≥ 0.08 | ≥ 0.12 | – |
Also compute and report: P(S2 right ∧ S1 wrong) and P(S1 right ∧ S2 wrong) on val. **A cascade only has value if the first is clearly > 0.** Per-class recall for both stages (AK, SCC, BK are usually the hardest; low BAcc is often just those).
External is **not a tuning target**. Expectation only: S2 should not be worse than S1 on melanoma sensitivity (v1: 0.135 vs 0.569).
**Gate G1** (end of Phase 1): Stage 2 ≥ Stage 1 + 0.02 on val. **Gate G2** (end of Phase 2): Stage 1 ≥ 0.65 on val. If G1 fails after all Stage-2 experiments within their time box → go to Case C, don't keep burning hours.

## 3. Resources and time budget (6 h wall clock = 360 min, includes buffer)
Hardware: RTX 3050 Laptop 4 GB VRAM, i5-12450H (4 threads set), Windows. Needs: ≥ 20 GB free disk (cache, features, npz outputs per seed), plugged in, high performance, no sleep, watch GPU temperature (thermal throttling inflates epoch time). Use `--workers 0`, `--bs 32` if OOM, AMP on. VRAM is 4 GB: **do not run two GPU trainings at once**; cached-feature head sweeps (tiny) may run alongside a Stage 1 training.

| Window (min) | Work |
|---|---|
| 0–20 | Phase 0: freeze v1, diagnostics (read-only) |
| 20–90 | Phase 1: Stage 2 experiments (cached features, cheap) — runs in parallel with Phase 2 trials |
| 20–200 | Phase 2: Stage 1 trials on seed 0 (≤ 4 trials, each ≤ 40 min incl. dump) |
| 200–220 | Lock config, `final_config.json`, `protocol_changes.md`, `measure_cost.py` |
| 220–315 | Phase 4: final runs (remaining seeds, ablations) |
| 315–340 | Phase 5: analysis, Grad-CAM, export, web app re-test |
| 340–360 | Buffer / paper handoff. **Hard stop at 345; report what exists.** |
**Measure first:** record seconds per epoch and minutes per full Stage 1 run (`T1`) in the first trial. Then compute:
`seeds_possible = 1 + floor(95 / T1)` (seed 0 comes from the winning trial; ~95 min is allocated to seeds 1–4). `N_seeds = min(5, seeds_possible)`. Stage 2 head runs are cheap (minutes each). The `--no_meta` Stage 1 ablation needs 1 extra `T1` on seed 0; do it last, skip if time is short. **Fallback ladder:** 5 seeds → 3 seeds → 2 seeds for ablations only. State the final seed counts in `protocol_changes.md` (human updates the paper's `\rNSeeds` text). Never silently report fewer.

## 4. Phase 0 — Freeze, diagnose (read-only), 20 min
1. Freeze v1 (rule 4). 2. Write `diagnose.py` (source only):
 - Logistic regression (sklearn, standardized features, `class_weight=balanced`, no metadata) on `feats_vits14_source.npy` → val/test BAcc. This is the key upper-bound check for Stage 2.
 - Per-class recall and confusion matrices for Stage 1 and Stage 2 (seed 0, val).
 - Training curves of Stage 1 and Stage 2 head (train loss, train BAcc, val BAcc per epoch): underfit or overfit? Did early stopping trigger early? Learning-rate trace.
 - Sanity: ImageNet-pretrained weights really loaded (compare a conv weight against a fresh torchvision download); labels ↔ features row alignment (check 20 random rows by image name); normalization constants; that metadata masking in training isn't applied at val.
 - Complementarity numbers (§2).
3. Report. The result decides priorities: if the linear probe ≫ 0.546 the Stage 2 head training is the bug; if ≈ 0.55 the features are the limit (go to E2.3–E2.8).

## 5. Phase 1 — Stage 2 improvement (cached features, cheap)
Work on seed 0 split, select by val BAcc. Time box 70 min total. Log each.
- **E2.1 head training fixes:** standardize features (mean/std from train); hidden {256, 512, 1024}; dropout {0.1, 0.3}; lr {3e-4, 1e-3, 3e-3}; wd {1e-4, 1e-2}; epochs up to 100 with cosine schedule and **patience 10** (patience 5 on noisy val BAcc may stop too early); label smoothing {0, 0.1}; batch 256; loss variants: inverse-frequency weights vs sqrt-inverse vs logit-adjusted CE. Keep metadata masking as is.
- **E2.2 richer frozen features** (re-extract once, cached): CLS + mean-pooled patch tokens (concat); CLS of last 4 layers (`get_intermediate_layers(n=4, return_class_token=True)`). Cost ≈ unchanged (negligible pooling). Extraction ≤ 15 min each.
- **E2.3 higher input resolution for DINOv2** (e.g. 336 = 24×24 patches): features at the same cache. C2 rises a lot (~2.5×+); that is acceptable and even helps the cascade story, but **re-measure FLOPs/latency** and use it consistently. Time box: extraction ≤ 30 min; skip if first 500 images extrapolate longer.
- **E2.4 ViT-B/14** (224, already cached): same head sweep; if clearly better than ViT-S by ≥ 0.02 on val, may become the main Stage 2 (C2 = 23.2 GFLOPs); else keep as ablation.
- **E2.5 hflip/vflip TTA on features** (optional, low priority): multiplies C2 by the number of views; only if everything else fails to reach G1, and the cost must be reported.
- **E2.6 partial fine-tuning** of the last 2–4 DINOv2 blocks + head (small LR 1e-5 for blocks, AMP, bs 32, ≤ 10 epochs, seed 0 only). **Only if G1 is still failing after E2.1–E2.4.** Time box 90 min. This changes "frozen encoder" to "partly fine-tuned encoder" — note it in `protocol_changes.md`; inference FLOPs unchanged.
Winner = best val BAcc (tie → cheaper C2). Then check G1.

## 6. Phase 2 — Stage 1 improvement (seed 0 trials, ≤ 4 trials, run in the background)
Start immediately after Phase 0. Add flags to `train_stage1.py` (keep defaults = v1). Each trial dumps the full npz so a winning trial can serve as final seed 0.
- **T1 recipe (do first):** 50 epochs max, warmup 2 epochs + cosine, patience 10, backbone lr {1e-4 → 3e-4}, head lr 1e-3, wd 1e-2 (AdamW), label smoothing 0.1, sqrt-inverse class weights or balanced sampler, EMA of weights (decay 0.999) evaluated on val.
- **T2 resolution:** train/eval at 256 (cache at 288 → random crop 256; center crop at eval). Cost ×~1.3, re-measure.
- **T3 augmentation for shift robustness (source-only, applied identically at test time where deterministic):** RandomResizedCrop scale (0.5,1), stronger ColorJitter (b/c/s ±0.3, hue ±0.05), small Gaussian blur, random erasing (p=0.25), optional **color constancy (Shades of Gray, p=6)** applied to *all* images as preprocessing (train, val, test, ext) — this changes the preprocessing cache, so only if time allows.
- **T4 regularization/calibration:** mixup/cutmix α=0.2 (check ECE after TS; revert if calibration worsens).
Rules: change one thing group at a time relative to the current best; every trial ≤ 40 min incl. dump; keep the best by val BAcc (tie: lower val ECE). Verify pretrained weights loaded (Phase 0). BatchNorm with bs 32–64 is fine; check no NaNs under AMP. Do **not** switch to MobileNetV3-Large — the paper's premise is Small (≈1M params, 0.06 GFLOPs); keep it a lightweight stage.
**Gate G2:** best Stage 1 val BAcc ≥ 0.65.

## 7. Phase 3 — Lock (15–20 min)
Write `final_config.json` (all hyperparameters, resolutions, feature type, class weights, epochs, TS). Update `train_stage1.py` / `stage2.py` defaults or CLI so one command per stage reproduces it. Write `protocol_changes.md`: every deviation from the paper's Table II and Section IV-B. Re-run `measure_cost.py` for the final architecture. Re-check complementarity on val with the final models. Report gates G1/G2.

## 8. Phase 4 — Final runs
Order (stop adding when the clock says so; always finish whole seeds, never a partial seed):
1. Stage 2 head, final feature type, **all seeds 0–4** (cheap).
2. Stage 1 final recipe, seeds 1…(N_seeds−1) sequentially in the background (`prep_data.py --seed S` first; `--workers 0`).
3. Ablations in priority order: Stage 2 `--no_meta` (all seeds, cheap) → ViT-B head (all seeds, cheap; extraction already done) → temperature scaling off (analysis only) → Stage 1 `--no_meta` (seed 0 only, last).
Per run, append time + val BAcc to `experiments.md`. If a run diverges/NaNs, fix and rerun that seed only; don't drop it silently.

## 9. Phase 5 — Regenerate everything
`python routers.py`, `python gradcam.py --seed 0 --router auto`, `python export_cascade.py --seed 0 --router auto --esc 0.30`, restart the backend with the new `models/` + `cascade_config.json`, re-run the FastAPI parity test **and start `uvicorn` + the frontend for a live check** (upload one image per model, one with metadata missing). Verify sanity asserts in `routers.py` still pass (p=0==S1, p=1==S2, random G≈0, oracle G=1). Update `results_summary.md`, `README.md` (commands + final config + seed counts). Compare v1 vs v2 in a small table (`v1_vs_v2.md`) for the human.
Also add to `routers.py` if missing: a printed line with **Stage 2 − Stage 1** BAcc and oracle headroom for both domains, and an "accuracy at matched compute" row (BAcc of best router at the escalation rate that costs 25% / 50% of C2).

## 10. Stop-loss rules
- If G1 still fails after E2.1–E2.4 **and** E2.6 (when attempted), stop all Stage 2 work. Finish Phase 4–5 with the best Stage 2 found, label results as Case C.
- If a trial is projected to exceed its time box, kill it and log "aborted (time)".
- At minute 200 lock the config no matter what.
- At minute 315 start Phase 5 even if ablations are incomplete; report which are missing.
- Never extend the budget by dropping the live web-app test or the sanity asserts.

## 11. Paper decision tree (the agent drafts only from `results_summary.md`; the human approves)
- **Case A (G1 met, Stage 2 ≥ Stage 1 + 0.02):** original framing holds. H1 is testable; report escalation rate at which each router comes within 1 point of Stage 2 and the saving 1−p−C1/C2. Keep H2/H3 wording tied to *both* AUROC and G.
- **Case B (0 ≤ Stage 2 − Stage 1 < 0.02):** say headroom is limited; report oracle headroom and complementarity; no "99% saving" claims.
- **Case C (Stage 2 ≤ Stage 1):** reframe: the foundation-model stage did not dominate the fine-tuned lightweight model; the contribution is the evaluation of routing-signal reliability under shift (error-detection AUROC collapse) and the metadata analysis; remove "large models improve accuracy" as a premise; state the melanoma-sensitivity risk of escalating to a weaker Stage 2.
In every case: H2 is judged on error-detection AUROC *and* routing gain G with CIs; speculative explanations (e.g. why R4 gains despite low AUROC) are labelled as hypotheses; Grad-CAM stays descriptive (N small, one seed); disclose seeds per ablation; disclose the hyperparameter search on source val (`experiments.md` count of configs tried); Wilcoxon with 5 seeds cannot go below p = 0.0625 — rely on paired differences + CIs.
Required paper edits list (write `paper_edits.md`): abstract sentences, intro premise, Section III-C/D (architecture/resolution/features), Table II config, Section IV-A (seeds), V-B (H1), V-C (H2 label), discussion (deployment, melanoma sensitivity), limitations (search on val, seeds), conclusion.

## 12. Checkpoint report (after every phase and every ~60 min)
`Phase N done/blocked` · minutes used / remaining · what ran · key numbers (val BAcc, ECE, S2−S1, complementarity) · gate status · experiments added to `experiments.md` · bugs fixed (file + one line) · decision needed from the human · next step.

## 13. Pitfalls
- Early stopping on a noisy val BAcc with patience 5 stops too early → patience 10 and EMA.
- Class-weighted loss plus balanced sampler double-counts imbalance; use one.
- AMP NaNs → lower LR, grad clip 1.0.
- DataLoader hangs on Windows → `--workers 0`; CPU decode is the bottleneck, so keep `cache256` (or `cache288`).
- A change of resolution or preprocessing must be applied to **all** splits and to the web app inference path identically.
- If external BAcc ≥ source BAcc or a router beats the oracle → row-alignment bug.
- Do not pick the best seed; report all seeds.