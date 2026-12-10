"""diagnose.py -- Phase 0 read-only diagnostics (SOURCE train/val/cal ONLY; zero test or external access)."""
import os
import numpy as np
import pandas as pd
import torch
import torchvision
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from common import CLASSES, CLASS_TO_ID, FEATS_DIR, MEAN, STD, LesionDS, Stage1, Stage2Head, encode_meta


def fit_ts(logits, y):
    def nll(log_t):
        t = np.exp(log_t)
        z = logits / t
        z -= z.max(axis=1, keepdims=True)
        return float(np.mean(np.log(np.exp(z).sum(axis=1)) - z[np.arange(len(y)), y]))
    return float(np.exp(minimize_scalar(nll, bounds=(-3.0, 3.0), method="bounded").x))


def ece(probs, y, n_bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == y).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    out = 0.0
    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        m = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if m.any():
            out += (m.sum() / len(y)) * abs(acc[m].mean() - conf[m].mean())
    return float(out)


def main():
    src = pd.read_csv("source_split_seed0.csv")
    y_all = src["label"].map(CLASS_TO_ID).values
    idx = {sp: np.where(src["split"] == sp)[0] for sp in ["train", "val", "cal"]}

    s1 = np.load("runs/seed0/stage1.npz")
    s2 = np.load("runs/seed0/stage2_vits14.npz")

    # 1. Sanity checks: labels, normalization, pretrained weights, val masking
    assert np.array_equal(s1["val_y"], y_all[idx["val"]])
    assert np.array_equal(s2["val_y"], y_all[idx["val"]])
    print("=== 1. SANITY CHECKS ===")
    print(f"Normalization: MEAN={MEAN}, STD={STD}")
    val_111_vs_000 = np.abs(s1["val_111_logits"] - s1["val_000_logits"]).max()
    print(f"Val mask check: max|val_111 - val_000| = {val_111_vs_000:.4f} (>0 confirms val_111 uses metadata)")

    tv_w = torchvision.models.mobilenet_v3_small(
        weights=torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    ).features[0][0].weight.detach()
    s1_init = Stage1(use_meta=True, pretrained=True).features[0][0].weight.detach()
    s1_rand = Stage1(use_meta=True, pretrained=False).features[0][0].weight.detach()
    sd_ckpt = torch.load("runs/seed0/stage1.pt", map_location="cpu")
    s1_trained = sd_ckpt["features.0.0.weight"].detach()
    print(
        f"Pretrained check: |Stage1(pretrained=True) - IMAGENET1K_V1| = {(s1_init - tv_w).abs().max().item():.2e}; "
        f"|trained - IMAGENET1K_V1| = {(s1_trained - tv_w).abs().mean().item():.4f}; "
        f"|rand - IMAGENET1K_V1| = {(s1_rand - tv_w).abs().mean().item():.4f}"
    )

    # Alignment check on 20 random rows against DINOv2 vits14
    feats_vits = np.load(os.path.join(FEATS_DIR, "feats_vits14_source.npy"))
    rng = np.random.default_rng(0)
    pick = rng.choice(len(src), size=20, replace=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(dev).eval()
    ds20 = LesionDS(src.iloc[pick].reset_index(drop=True), train=False)
    with torch.no_grad():
        xs = torch.stack([ds20[i][0] for i in range(20)]).to(dev)
        recomp = dino(xs).cpu().numpy()
    cached20 = feats_vits[pick]
    cos = np.sum(recomp * cached20, axis=1) / (
        np.linalg.norm(recomp, axis=1) * np.linalg.norm(cached20, axis=1)
    )
    print(f"Feature alignment (20 random rows): min_cos={cos.min():.6f}, max_abs_diff={np.abs(recomp - cached20).max():.2e}")

    # 2. Linear probe upper bound on cached DINOv2 features (no metadata)
    print("\n=== 2. LINEAR PROBE CHECK ON FROZEN FEATURES (NO METADATA) ===")
    for arch in ["vits14", "vitb14"]:
        fp = os.path.join(FEATS_DIR, f"feats_{arch}_source.npy")
        if not os.path.exists(fp):
            continue
        F_all = np.load(fp)
        sc = StandardScaler().fit(F_all[idx["train"]])
        X_tr, X_va = sc.transform(F_all[idx["train"]]), sc.transform(F_all[idx["val"]])
        y_tr, y_va = y_all[idx["train"]], y_all[idx["val"]]
        for C in [0.01, 0.1, 1.0]:
            clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=C)
            clf.fit(X_tr, y_tr)
            b_tr = balanced_accuracy_score(y_tr, clf.predict(X_tr))
            b_va = balanced_accuracy_score(y_va, clf.predict(X_va))
            print(f"{arch} LogReg (C={C:4.2f}): train BAcc={b_tr:.4f} | val BAcc={b_va:.4f}")

    # 3. Train vs Val BAcc + ECE + per-class recall + confusion matrices
    print("\n=== 3. STAGE 1 & STAGE 2 TRAIN VS VAL DIAGNOSTICS (SEED 0) ===")
    y_tr, y_va = y_all[idx["train"]], y_all[idx["val"]]
    s1_tr_bacc = balanced_accuracy_score(y_tr, s1["train_111_logits"].argmax(1))
    s1_va_logits = s1["val_111_logits"]
    s1_va_pred = s1_va_logits.argmax(1)
    s1_va_bacc = balanced_accuracy_score(y_va, s1_va_pred)
    t_star = fit_ts(s1["cal_111_logits"], s1["cal_y"])
    s1_va_ece_raw = ece(softmax(s1_va_logits, axis=1), y_va)
    s1_va_ece_ts = ece(softmax(s1_va_logits / t_star, axis=1), y_va)
    print(f"Stage 1: train BAcc={s1_tr_bacc:.4f} | val BAcc={s1_va_bacc:.4f} | val ECE raw={s1_va_ece_raw:.4f} | TS(T*={t_star:.3f})={s1_va_ece_ts:.4f}")

    ms, as_ = map(torch.from_numpy, encode_meta(src))
    Fs = torch.from_numpy(feats_vits.copy())
    head = Stage2Head(Fs.shape[1], use_meta=True)
    head.load_state_dict(torch.load("runs/seed0/stage2_vits14.pt", map_location="cpu"))
    head.eval()
    with torch.no_grad():
        s2_tr_pred = head(Fs[idx["train"]], ms[idx["train"]], as_[idx["train"]]).argmax(1).numpy()
    s2_tr_bacc = balanced_accuracy_score(y_tr, s2_tr_pred)
    s2_va_logits = s2["val_111_logits"]
    s2_va_pred = s2_va_logits.argmax(1)
    s2_va_bacc = balanced_accuracy_score(y_va, s2_va_pred)
    s2_va_ece = ece(softmax(s2_va_logits, axis=1), y_va)
    print(f"Stage 2 (vits14): train BAcc={s2_tr_bacc:.4f} | val BAcc={s2_va_bacc:.4f} | val ECE={s2_va_ece:.4f}")

    for name, pred in [("Stage 1", s1_va_pred), ("Stage 2 (vits14)", s2_va_pred)]:
        cm = confusion_matrix(y_va, pred, labels=list(range(len(CLASSES))))
        rec = cm.diagonal() / np.maximum(cm.sum(1), 1)
        print(f"\n{name} val per-class recall:")
        print("  " + ", ".join(f"{c}={r:.3f}" for c, r in zip(CLASSES, rec)))
        print(f"{name} val confusion matrix (rows=true {CLASSES}, cols=pred):")
        print(cm)

    # 4. Complementarity on val
    print("\n=== 4. VAL COMPLEMENTARITY (SEED 0) ===")
    r1 = s1_va_pred == y_va
    r2 = s2_va_pred == y_va
    print(f"P(S2 right & S1 wrong) = {(r2 & ~r1).mean():.4f}")
    print(f"P(S1 right & S2 wrong) = {(r1 & ~r2).mean():.4f}")
    print(f"P(both right)          = {(r1 & r2).mean():.4f}")
    print(f"P(both wrong)          = {(~r1 & ~r2).mean():.4f}")
    oracle_pred = np.where(r2 & ~r1, s2_va_pred, s1_va_pred)
    oracle_bacc = balanced_accuracy_score(y_va, oracle_pred)
    headroom = oracle_bacc - max(s1_va_bacc, s2_va_bacc)
    print(f"Stage 2 - Stage 1 val BAcc = {s2_va_bacc - s1_va_bacc:+.4f}")
    print(f"Oracle val BAcc = {oracle_bacc:.4f} | Oracle headroom = {headroom:+.4f}")


if __name__ == "__main__":
    main()
