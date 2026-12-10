# Required Paper Edits (v2 Results — Case C / Honest Framing)

Checklist of edits to apply to `paper_fixed.tex` based strictly on `cascade/results_summary.md` (`N=3` seeds `[0, 1, 2]`), `protocol_changes.md`, and `experiments.md`.

1. **Abstract (line 79):**
   - Replace the `"99% saving at 0% escalation"` wording (`\rEscWithin{}` / `\rSaving{}`) with honest **Case C** framing: frozen DINOv2 ViT-S/14 matched fine-tuned MobileNetV3-Small on source test (`0.584` vs `0.586`, `S2 - S1 = -0.002`) despite 105× higher FLOPs (`6.14` vs `0.058` GFLOPs), while selective confidence routing at 25% of Stage 2 compute reached `0.611` BAcc (`+0.025` above both standalone stages; oracle headroom `+0.123`).
   - Update cross-device shift sentence for **H2 (not supported)**: `R1` AUROC fell from `0.747` to `0.630`, while `R2` (entropy, `G=0.147`) and `R1` (`G=0.113`) outperformed `R3` (`0.107`) and `R4` (`0.093`).
   - Update metadata sentence for **H3 (not supported)**: `R6` (`0.584` src / `0.351` ext) did not beat `R1` (`0.585` / `0.352`) at `0/3` metadata.

2. **Introduction (lines 91, 95–97):**
   - Soften premise `"large models improve accuracy"` — note that frozen general-purpose foundation models (`ViT-S/14`) do not automatically dominate task-fine-tuned compact CNNs (`MobileNetV3-Small`), though complementarity remains substantial (`> +0.12` oracle headroom).

3. **Section III-C/D (Stage 1 & Stage 2 Methods) & Table II (`tab:hparams`):**
   - **Stage 1:** update Table II & text to `50` epochs max, `2`-epoch linear warmup + cosine schedule, patience `10`, backbone lr `3e-4`, head lr `1e-3`, wd `1e-2`, label smoothing `0.1`, `sqrt`-inverse class weights, `EMA` (`0.999`), grad clip `1.0`.
   - **Stage 2:** update text & Table II to frozen DINOv2 `ViT-S/14` concatenated last-4 CLS tokens + final mean-pooled patch tokens (`1920-d`, single forward pass, `23.08M` total params, `6.14` GFLOPs), train-split feature standardization, `512`-unit hidden MLP, dropout `0.5` (`0.3` for ViT-B `last4`), lr `3e-4`, wd `1e-2`, `bs=256`, `100` epochs cosine / patience `10`, logit-adjusted CE.

4. **Section IV-A (Splits & Seeds) & IV-B:**
   - State `N=3` seeds (`0, 1, 2`) due to GPU training time budget (`~34–50 min` per Stage 1 run on 4 GB VRAM) and disclose that a limited hyperparameter and representation search (`experiments.md`, 34 configs across Phase 1 & Phase 2) was conducted strictly on **source validation** (`seed 0`).
   - State that `Stage 1 --no_meta` ablation ran on seed `0` (`n=1/3`), while all other ablations ran across all `3` seeds (`n=3/3`).

5. **Section V-B (H1 & Accuracy–Compute Trade-off):**
   - Report `S2 - S1 = -0.002 ± 0.051` (src) and `-0.049 ± 0.029` (ext), oracle headroom `+0.123 ± 0.008` (src) and `+0.126 ± 0.013` (ext), and matched-compute accuracy (`R1 @ 25% C2 = 0.611`, `@ 50% C2 = 0.602`). Remove any `"99% saving"` implication.

6. **Section V-C (H2) & V-D (Prevalence Shift):**
   - Explicitly label **H2 as not supported**: `R1` (`0.113`, CI `[0.009, 0.227]`) and `R2` (`0.147`, CI `[0.041, 0.258]`) outperformed `R3` (`0.107`) and `R4` (`0.093`, CI `[-0.022, 0.233]`), and `R4` AUROC dropped to `0.532` vs `R2` `0.637`.
   - Report `\rResidual{}` = **`61%`** (`0.0290 / 0.0477`): 61% of external gain degradation persisted after class-prevalence balancing, with `R2` staying highest (`0.163`).

7. **Section V-E (Metadata), V-F (Ablations), V-G (Grad-CAM):**
   - **H3 not supported** (`R6 = 0.584 / 0.351` vs `R1 = 0.585 / 0.352` at `0/3`).
   - Ablations (`Ext BAcc@30%`): Full `0.375 ± 0.027`, ViT-B `0.377 ± 0.025` (`G=0.172`), No meta S1 `0.362` (seed 0), No meta S2 `0.373 ± 0.019` (`G=0.160`), No TS `0.377 ± 0.027`.
   - Grad-CAM (`R2` @ 30% cal threshold, seed 0, `N=8`): Source Esc Del `0.188` / Ins `0.465`, Source Ret Del `0.696` / Ins `0.795`; Ext Esc Del `0.312` / Ins `0.477`, Ext Ret Del `0.342` / Ins `0.622`. Keep descriptive.

8. **Section VI (Discussion) & VII (Conclusion):**
   - Emphasize the **melanoma sensitivity safety risk** externally: Stage 2 external melanoma sensitivity was only `0.128 ± 0.062` vs Stage 1 `0.372 ± 0.125`, meaning escalating smartphone images to a frozen dermoscopy-probed ViT-S/14 can *miss* melanomas without domain adaptation.
   - Note limitations: limited source-val search, `N=3` seeds (min exact two-sided Wilcoxon `p = 0.25`), `Stage 1 --no_meta` on seed 0 only.
   - Restate the honest **Case C** conclusion matching H1–H3.
