"""routers.py -- Phase 5: temperature scaling, R1-R6 routing, shift & availability analyses,
bootstrap CIs, and paper outputs (results_macros.tex, tables/*.tex, figs/*.pdf, results_summary.md).

Usage:
  python routers.py
"""
import json
import os
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from common import CLASSES, K, MASK_COMBOS, encode_meta

warnings.filterwarnings("ignore", category=FutureWarning)

ROUTERS = ["R1", "R2", "R3", "R4", "R5", "R6"]
ROUTER_LABELS = {
    "R1": "R1 (confidence)",
    "R2": "R2 (entropy)",
    "R3": "R3 (conformal set size)",
    "R4": "R4 (feature distance)",
    "R5": "R5 (learned)",
    "R6": "R6 (availability-aware)",
}
P_GRID = np.linspace(0.0, 1.0, 101)
TRAPZ = getattr(np, "trapezoid", None) or np.trapz


def tex_esc(s):
    s = str(s)
    return s.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def discover_seeds():
    if not os.path.isdir("runs"):
        return []
    seeds = []
    for d in os.listdir("runs"):
        if d.startswith("seed") and d[4:].isdigit():
            s = int(d[4:])
            if (
                os.path.exists(f"runs/seed{s}/stage1.npz")
                and os.path.exists(f"runs/seed{s}/stage2_vits14.npz")
                and os.path.exists(f"source_split_seed{s}.csv")
            ):
                seeds.append(s)
    return sorted(seeds)


def fit_temperature(logits, y):
    def nll(log_t):
        t = np.exp(log_t)
        z = logits / t
        z -= z.max(axis=1, keepdims=True)
        lse = np.log(np.exp(z).sum(axis=1))
        return float(np.mean(lse - z[np.arange(len(y)), y]))

    res = minimize_scalar(nll, bounds=(-3.0, 3.0), method="bounded")
    return float(np.exp(res.x))


def compute_ece(probs, y, n_bins=15):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for lo, hi in zip(bins[:-1], bins[1:]):
        if lo == 0.0:
            m = (conf >= lo) & (conf <= hi)
        else:
            m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += (m.sum() / n) * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def mel_sensitivity(y, yhat):
    mel = y == 0
    return float((yhat[mel] == 0).mean()) if mel.any() else float("nan")


def r1_score(p1):
    return 1.0 - p1.max(axis=1)


def r2_score(p1):
    p = np.clip(p1, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def fit_aps_qhat(p1_cal, y_cal, alpha=0.10):
    order = np.argsort(-p1_cal, axis=1)
    sorted_p = np.take_along_axis(p1_cal, order, axis=1)
    csum = np.cumsum(sorted_p, axis=1)
    pos = np.where(order == y_cal[:, None])[1]
    sigma = csum[np.arange(len(y_cal)), pos]
    n = len(y_cal)
    q_level = min(float(np.ceil((n + 1) * (1.0 - alpha)) / n), 1.0)
    return float(np.quantile(sigma, q_level, method="higher"))


def r3_score(p1, q_hat):
    order = np.argsort(-p1, axis=1)
    sorted_p = np.take_along_axis(p1, order, axis=1)
    csum = np.cumsum(sorted_p, axis=1)
    set_size = np.argmax(csum >= q_hat, axis=1) + 1
    return set_size.astype(float) + 1e-3 * r1_score(p1)


def l2_norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class R5MLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_r5(r1_cal, r2_cal, phi_cal, y1_cal, y2_cal, y_cal, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 100)
    x_raw = np.column_stack([r1_cal, r2_cal, l2_norm(phi_cal)]).astype(np.float32)
    g = ((y2_cal == y_cal) & (y1_cal != y_cal)).astype(np.float32)

    idx_pos = np.where(g == 1)[0]
    idx_neg = np.where(g == 0)[0]
    if len(idx_pos) < 5:
        # degenerate fallback: constant mean predictor
        p_const = float(g.mean()) if len(g) else 0.0
        return lambda r1, r2, phi: np.full(len(r1), p_const, dtype=float)

    rng.shuffle(idx_pos)
    rng.shuffle(idx_neg)
    vp = max(1, int(0.2 * len(idx_pos)))
    vn = max(1, int(0.2 * len(idx_neg)))
    va_idx = np.concatenate([idx_pos[:vp], idx_neg[:vn]])
    tr_idx = np.concatenate([idx_pos[vp:], idx_neg[vn:]])

    mu = x_raw[tr_idx].mean(axis=0, keepdims=True)
    sd = np.maximum(x_raw[tr_idx].std(axis=0, keepdims=True), 1e-6)
    x_tr = torch.from_numpy((x_raw[tr_idx] - mu) / sd)
    y_tr = torch.from_numpy(g[tr_idx])
    x_va = torch.from_numpy((x_raw[va_idx] - mu) / sd)
    y_va = g[va_idx]

    pos_w = torch.tensor([(len(y_tr) - y_tr.sum()) / max(y_tr.sum().item(), 1.0)], dtype=torch.float32)
    model = R5MLP(x_raw.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    best_auc, bad, best_state = -1.0, 0, {k: v.clone() for k, v in model.state_dict().items()}
    for _ in range(100):
        model.train()
        perm = torch.randperm(len(x_tr))
        for i in range(0, len(perm), 128):
            b = perm[i : i + 128]
            loss = crit(model(x_tr[b]), y_tr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(x_va)).numpy()
        auc = roc_auc_score(y_va, pv) if len(np.unique(y_va)) > 1 else 0.5
        if auc > best_auc:
            best_auc, bad = auc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 15:
                break

    model.load_state_dict(best_state)
    model.eval()

    def predict(r1, r2, phi):
        xr = np.column_stack([r1, r2, l2_norm(phi)]).astype(np.float32)
        xn = torch.from_numpy((xr - mu) / sd)
        with torch.no_grad():
            return torch.sigmoid(model(xn)).numpy()

    return predict


def r6_features(r1, r2, a_eff):
    abar = a_eff.mean(axis=1)
    return np.column_stack([r1, r2, abar, r1 * abar, r2 * abar])


def fit_r6(s1, a_cal, t_star):
    y_cal = s1["cal_y"]
    xs, ys = [], []
    for combo in MASK_COMBOS:
        m_vec = np.array([int(c) for c in combo], dtype=np.float32)[None, :]
        a_eff = a_cal * m_vec
        z = s1[f"cal_{combo}_logits"]
        p1 = softmax(z / t_star, axis=1)
        err = (z.argmax(axis=1) != y_cal).astype(int)
        xs.append(r6_features(r1_score(p1), r2_score(p1), a_eff))
        ys.append(err)
    X = np.vstack(xs)
    Y = np.concatenate(ys)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X, Y)
    return clf


def bacc_curve_from_order(order, y, y1, y2):
    n = len(y)
    tot = np.bincount(y, minlength=K)
    present = tot > 0
    tp0 = np.bincount(y[y1 == y], minlength=K).astype(np.float64)
    d = ((y2 == y).astype(np.int8) - (y1 == y).astype(np.int8))[order]
    y_ord = y[order]
    ks = np.rint(P_GRID * n).astype(int)
    tp_k = np.repeat(tp0[None, :], len(ks), axis=0)
    for c in np.where(present)[0]:
        cs = np.concatenate([[0], np.cumsum(d * (y_ord == c), dtype=np.int64)])
        tp_k[:, c] += cs[ks]
    return (tp_k[:, present] / tot[present]).mean(axis=1)


def eval_curve(score, y, y1, y2, seed=0):
    rng = np.random.default_rng(seed)
    noisy = score + rng.uniform(0.0, 1e-9, size=len(y))
    order = np.argsort(-noisy, kind="mergesort")
    return bacc_curve_from_order(order, y, y1, y2), None


def random_curve(y, y1, y2, seed=0, n_perm=20):
    rng = np.random.default_rng(seed + 999)
    n = len(y)
    bacc_acc = np.zeros(len(P_GRID))
    for _ in range(n_perm):
        bacc_acc += bacc_curve_from_order(rng.permutation(n), y, y1, y2)
    return bacc_acc / n_perm, None


def fixed_esc_bacc(score, y, y1, y2, frac, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    k = int(round(frac * n))
    noisy = score + rng.uniform(0.0, 1e-9, size=n)
    order = np.argsort(-noisy, kind="mergesort")
    pred = y1.copy()
    if k > 0:
        pred[order[:k]] = y2[order[:k]]
    return float(balanced_accuracy_score(y, pred))


def norm_gain(bacc_c, bacc_rand, bacc_oracle):
    ar = float(TRAPZ(bacc_c, P_GRID))
    arand = float(TRAPZ(bacc_rand, P_GRID))
    aora = float(TRAPZ(bacc_oracle, P_GRID))
    denom = aora - arand
    if abs(denom) < 1e-12:
        return 0.0
    return (ar - arand) / denom


def balanced_resample_gains(scores_dict, y, y1, y2, seed=0, n_repeats=50, n_per_class=200):
    rng = np.random.default_rng(seed + 500)
    cls_idx = [np.where(y == c)[0] for c in range(K)]
    gains = {r: [] for r in ROUTERS}
    for rep in range(n_repeats):
        idx = np.concatenate([rng.choice(ci, size=n_per_class, replace=True) for ci in cls_idx])
        yb, y1b, y2b = y[idx], y1[idx], y2[idx]
        rb, _ = random_curve(yb, y1b, y2b, seed=seed * 100 + rep, n_perm=5)
        ora_sc = ((y2b == yb) & (y1b != yb)).astype(float)
        ob, _ = eval_curve(ora_sc, yb, y1b, y2b, seed=seed * 100 + rep)
        for r in ROUTERS:
            cb, _ = eval_curve(scores_dict[r][idx], yb, y1b, y2b, seed=seed * 100 + rep)
            gains[r].append(norm_gain(cb, rb, ob))
    return {r: float(np.mean(gains[r])) for r in ROUTERS}


def run_seed(seed):
    src = pd.read_csv(f"source_split_seed{seed}.csv")
    ext = pd.read_csv("external.csv")
    s1 = np.load(f"runs/seed{seed}/stage1.npz")
    s2 = np.load(f"runs/seed{seed}/stage2_vits14.npz")

    parts = {sp: src[src["split"] == sp].reset_index(drop=True) for sp in ["val", "cal", "test"]}
    _, a_val = encode_meta(parts["val"])
    _, a_cal = encode_meta(parts["cal"])
    _, a_test = encode_meta(parts["test"])
    _, a_ext = encode_meta(ext)
    avail = {"val": a_val, "cal": a_cal, "test": a_test, "ext": a_ext}
    groups = {"test": parts["test"]["group"].values, "ext": ext["group"].values}

    # Temperature scaling on cal_111
    t_star = fit_temperature(s1["cal_111_logits"], s1["cal_y"])

    # Fit APS q_hat on cal_111
    p1_cal = softmax(s1["cal_111_logits"] / t_star, axis=1)
    q_hat = fit_aps_qhat(p1_cal, s1["cal_y"], alpha=0.10)

    # Fit kNN bank on train_111_phi; select k on val_111
    bank = l2_norm(s1["train_111_phi"])
    nn_idx = NearestNeighbors(n_neighbors=50, metric="euclidean").fit(bank)
    dists_val, _ = nn_idx.kneighbors(l2_norm(s1["val_111_phi"]))
    err_val = (s1["val_111_logits"].argmax(1) != s1["val_y"]).astype(int)
    best_k, best_k_auc = 10, -1.0
    for k in [5, 10, 20, 50]:
        sc = dists_val[:, :k].mean(axis=1)
        auc = roc_auc_score(err_val, sc)
        if auc > best_k_auc:
            best_k_auc, best_k = auc, k

    # Fit R5 on cal_111
    r5_fn = fit_r5(
        r1_score(p1_cal),
        r2_score(p1_cal),
        s1["cal_111_phi"],
        s1["cal_111_logits"].argmax(1),
        s2["cal_111_logits"].argmax(1),
        s1["cal_y"],
        seed=seed,
    )

    # Fit R6 on cal stacked over all 8 masks
    r6_clf = fit_r6(s1, a_cal, t_star)

    def score_split(sp, mask="111"):
        z1 = s1[f"{sp}_{mask}_logits"]
        phi = s1[f"{sp}_{mask}_phi"]
        p1 = softmax(z1 / t_star, axis=1)
        r1 = r1_score(p1)
        r2 = r2_score(p1)
        r3 = r3_score(p1, q_hat)
        d, _ = nn_idx.kneighbors(l2_norm(phi), n_neighbors=best_k)
        r4 = d.mean(axis=1)
        r5 = r5_fn(r1, r2, phi)
        m_vec = np.array([int(c) for c in mask], dtype=np.float32)[None, :]
        a_eff = avail[sp] * m_vec
        r6 = r6_clf.predict_proba(r6_features(r1, r2, a_eff))[:, 1]
        return {"R1": r1, "R2": r2, "R3": r3, "R4": r4, "R5": r5, "R6": r6}, p1

    out = {"seed": seed, "T_star": t_star, "q_hat": q_hat, "best_k": best_k, "groups": groups}
    for sp in ["test", "ext"]:
        y = s1[f"{sp}_y"]
        assert np.array_equal(y, s2[f"{sp}_y"])
        z1 = s1[f"{sp}_111_logits"]
        z2 = s2[f"{sp}_111_logits"]
        y1 = z1.argmax(1)
        y2 = z2.argmax(1)
        scores, p1 = score_split(sp, "111")
        p2 = softmax(z2, axis=1)

        b1 = float(balanced_accuracy_score(y, y1))
        b2 = float(balanced_accuracy_score(y, y2))
        mf1_1 = float(f1_score(y, y1, average="macro", zero_division=0))
        mf1_2 = float(f1_score(y, y2, average="macro", zero_division=0))
        ece1 = compute_ece(p1, y)
        ece2 = compute_ece(p2, y)
        mel1 = mel_sensitivity(y, y1)
        mel2 = mel_sensitivity(y, y2)

        err1 = (y1 != y).astype(int)
        aurocs = {r: float(roc_auc_score(err1, scores[r])) for r in ROUTERS}

        rand_c, rand_mf1 = random_curve(y, y1, y2, seed=seed)
        ora_sc = ((y2 == y) & (y1 != y)).astype(float)
        ora_c, ora_mf1 = eval_curve(ora_sc, y, y1, y2, seed=seed)

        curves, mf1_curves, gains = {}, {}, {}
        fixed20, fixed40 = {}, {}
        for r in ROUTERS:
            cb, cm = eval_curve(scores[r], y, y1, y2, seed=seed)
            # Sanity asserts
            assert abs(cb[0] - b1) < 1e-9, f"p=0 mismatch on {sp} {r}"
            assert abs(cb[-1] - b2) < 1e-9, f"p=1 mismatch on {sp} {r}"
            curves[r], mf1_curves[r] = cb, cm
            gains[r] = norm_gain(cb, rand_c, ora_c)
            fixed20[r] = fixed_esc_bacc(scores[r], y, y1, y2, 0.20, seed=seed)
            fixed40[r] = fixed_esc_bacc(scores[r], y, y1, y2, 0.40, seed=seed)

        assert abs(norm_gain(rand_c, rand_c, ora_c)) < 0.05
        assert abs(norm_gain(ora_c, rand_c, ora_c) - 1.0) < 1e-9
        fixed20["Random"] = float(rand_c[20])
        fixed40["Random"] = float(rand_c[40])
        fixed20["Oracle"] = float(ora_c[20])
        fixed40["Oracle"] = float(ora_c[40])

        bal_gains = balanced_resample_gains(scores, y, y1, y2, seed=seed)

        # Metadata availability sweep at 30% escalation
        meta_sweep = {r: {lvl: [] for lvl in range(4)} for r in ["R1", "R2", "R6", "R4", "Random"]}
        for combo in MASK_COMBOS:
            lvl = sum(int(c) for c in combo)
            sc_m, _ = score_split(sp, combo)
            y1_m = s1[f"{sp}_{combo}_logits"].argmax(1)
            y2_m = s2[f"{sp}_{combo}_logits"].argmax(1)
            for r in ["R1", "R2", "R6", "R4"]:
                meta_sweep[r][lvl].append(fixed_esc_bacc(sc_m[r], y, y1_m, y2_m, 0.30, seed=seed))
            rc_m, _ = random_curve(y, y1_m, y2_m, seed=seed, n_perm=10)
            meta_sweep["Random"][lvl].append(float(rc_m[30]))
        meta_lvl = {r: [float(np.mean(meta_sweep[r][lvl])) for lvl in range(4)] for r in meta_sweep}

        out[sp] = {
            "y": y, "y1": y1, "y2": y2, "scores": scores, "err1": err1,
            "s1": {"bacc": b1, "mf1": mf1_1, "ece": ece1, "mel": mel1},
            "s2": {"bacc": b2, "mf1": mf1_2, "ece": ece2, "mel": mel2},
            "aurocs": aurocs, "curves": curves, "rand_curve": rand_c, "ora_curve": ora_c,
            "gains": gains, "bal_gains": bal_gains,
            "fixed20": fixed20, "fixed40": fixed40,
            "meta_lvl": meta_lvl,
        }

    # Optional ViT-B standalone stats if present
    if os.path.exists(f"runs/seed{seed}/stage2_vitb14.npz"):
        s2b = np.load(f"runs/seed{seed}/stage2_vitb14.npz")
        out["vitb_alone"] = {}
        for sp in ["test", "ext"]:
            yb = s2b[f"{sp}_y"]
            z2b = s2b[f"{sp}_111_logits"]
            y2b = z2b.argmax(1)
            out["vitb_alone"][sp] = {
                "bacc": float(balanced_accuracy_score(yb, y2b)),
                "mf1": float(f1_score(yb, y2b, average="macro", zero_division=0)),
                "ece": compute_ece(softmax(z2b, axis=1), yb),
                "mel": mel_sensitivity(yb, y2b),
            }

    # Ablations on external (30% esc BAcc and G_R1)
    abls = {}
    configs = [
        ("Full (ViT-S, meta, TS)", "stage1.npz", "stage2_vits14.npz", True),
        ("ViT-B encoder", "stage1.npz", "stage2_vitb14.npz", True),
        ("No meta (Stage 1)", "stage1_nometa.npz", "stage2_vits14.npz", True),
        ("No meta (Stage 2)", "stage1.npz", "stage2_vits14_nometa.npz", True),
        ("No temperature scaling", "stage1.npz", "stage2_vits14.npz", False),
    ]
    for label, f1, f2, use_ts in configs:
        p_f1, p_f2 = f"runs/seed{seed}/{f1}", f"runs/seed{seed}/{f2}"
        if not (os.path.exists(p_f1) and os.path.exists(p_f2)):
            continue
        a1 = np.load(p_f1)
        a2 = np.load(p_f2)
        t_use = fit_temperature(a1["cal_111_logits"], a1["cal_y"]) if use_ts else 1.0
        ye = a1["ext_y"]
        z1e = a1["ext_111_logits"]
        z2e = a2["ext_111_logits"]
        y1e, y2e = z1e.argmax(1), z2e.argmax(1)
        r1e = r1_score(softmax(z1e / t_use, axis=1))
        b30 = fixed_esc_bacc(r1e, ye, y1e, y2e, 0.30, seed=seed)
        rc, _ = random_curve(ye, y1e, y2e, seed=seed, n_perm=20)
        oc, _ = eval_curve(((y2e == ye) & (y1e != ye)).astype(float), ye, y1e, y2e, seed=seed)
        c1, _ = eval_curve(r1e, ye, y1e, y2e, seed=seed)
        abls[label] = (b30, norm_gain(c1, rc, oc))
    out["ablations"] = abls
    return out


def bootstrap_ci(seed_runs, sp, n_boot=500, seed=42):
    rng = np.random.default_rng(seed)
    g_samples = {r: [] for r in ROUTERS}
    a_samples = {r: [] for r in ROUTERS}

    # Pre-index groups per seed
    grouped = []
    for sr in seed_runs:
        grps = sr["groups"][sp]
        uniq, inv = np.unique(grps, return_inverse=True)
        members = [np.where(inv == g)[0] for g in range(len(uniq))]
        grouped.append((sr[sp], members, len(uniq)))

    for b in range(n_boot):
        g_seed = {r: [] for r in ROUTERS}
        a_seed = {r: [] for r in ROUTERS}
        # For ext, share group indices across seeds because external.csv is identical
        shared_pick = None
        for sr_sp, members, n_g in grouped:
            if sp == "ext":
                if shared_pick is None:
                    shared_pick = rng.integers(0, n_g, size=n_g)
                pick = shared_pick
            else:
                pick = rng.integers(0, n_g, size=n_g)
            idx = np.concatenate([members[i] for i in pick])
            yb, y1b, y2b = sr_sp["y"][idx], sr_sp["y1"][idx], sr_sp["y2"][idx]
            errb = sr_sp["err1"][idx]
            rc, _ = random_curve(yb, y1b, y2b, seed=b, n_perm=3)
            oc, _ = eval_curve(((y2b == yb) & (y1b != yb)).astype(float), yb, y1b, y2b, seed=b)
            for r in ROUTERS:
                sc = sr_sp["scores"][r][idx]
                cb, _ = eval_curve(sc, yb, y1b, y2b, seed=b)
                g_seed[r].append(norm_gain(cb, rc, oc))
                if len(np.unique(errb)) > 1:
                    a_seed[r].append(roc_auc_score(errb, sc))
        for r in ROUTERS:
            g_samples[r].append(float(np.mean(g_seed[r])))
            if a_seed[r]:
                a_samples[r].append(float(np.mean(a_seed[r])))

    g_ci = {r: (float(np.percentile(g_samples[r], 2.5)), float(np.percentile(g_samples[r], 97.5))) for r in ROUTERS}
    a_ci = {r: (float(np.percentile(a_samples[r], 2.5)), float(np.percentile(a_samples[r], 97.5))) for r in ROUTERS}
    return g_ci, a_ci


def fmt_ms(vals):
    m, s = float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return f"{m:.3f} $\\pm$ {s:.3f}" if len(vals) > 1 else f"{m:.3f}"


def write_tables(seed_runs, costs, src_df, ext_df):
    os.makedirs("tables", exist_ok=True)

    # 1. tab_dist.tex
    lines = ["\\begin{tabular}{lrr}", "\\toprule", "Class & ISIC 2019 & PAD-UFES-20 \\\\", "\\midrule"]
    for c in CLASSES:
        n1 = int((src_df["label"] == c).sum())
        n2 = int((ext_df["label"] == c).sum())
        lines.append(f"{c} & {n1:,} & {n2:,} \\\\")
    lines += ["\\midrule", f"Total & {len(src_df):,} & {len(ext_df):,} \\\\", "\\bottomrule", "\\end{tabular}"]
    with open("tables/tab_dist.tex", "w") as f:
        f.write("\n".join(lines) + "\n")

    # 2. tab_stages.tex
    lines = [
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Stage & Par. (M) & GFLOPs & CPU ms & BAcc (src) & BAcc (ext) \\\\",
        "\\midrule",
    ]
    s1_src = [r["test"]["s1"]["bacc"] for r in seed_runs]
    s1_ext = [r["ext"]["s1"]["bacc"] for r in seed_runs]
    s2_src = [r["test"]["s2"]["bacc"] for r in seed_runs]
    s2_ext = [r["ext"]["s2"]["bacc"] for r in seed_runs]
    lines.append(
        f"S1 (MobileNetV3-S) & {costs['s1']['params_m']:.2f} & {costs['s1']['gflops']:.3f} & {costs['s1']['ms']:.1f} & {fmt_ms(s1_src)} & {fmt_ms(s1_ext)} \\\\"
    )
    lines.append(
        f"S2 (DINOv2 ViT-S/14) & {costs['s2_vits']['params_m']:.2f} & {costs['s2_vits']['gflops']:.2f} & {costs['s2_vits']['ms']:.1f} & {fmt_ms(s2_src)} & {fmt_ms(s2_ext)} \\\\"
    )
    vitb_runs = [r["vitb_alone"] for r in seed_runs if "vitb_alone" in r]
    if vitb_runs:
        vb_src = [x["test"]["bacc"] for x in vitb_runs]
        vb_ext = [x["ext"]["bacc"] for x in vitb_runs]
        lines.append(
            f"S2 (DINOv2 ViT-B/14) & {costs['s2_vitb']['params_m']:.2f} & {costs['s2_vitb']['gflops']:.2f} & {costs['s2_vitb']['ms']:.1f} & {fmt_ms(vb_src)} & {fmt_ms(vb_ext)} \\\\"
        )
    else:
        lines.append(
            f"S2 (DINOv2 ViT-B/14) & {costs['s2_vitb']['params_m']:.2f} & {costs['s2_vitb']['gflops']:.2f} & {costs['s2_vitb']['ms']:.1f} & -- & -- \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open("tables/tab_stages.tex", "w") as f:
        f.write("\n".join(lines) + "\n")

    # 3. tab_fixed.tex
    lines = [
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Router & Src 20\\% & Src 40\\% & Ext 20\\% & Ext 40\\% \\\\",
        "\\midrule",
    ]
    for r in ROUTERS + ["Random", "Oracle"]:
        s20 = [sr["test"]["fixed20"][r] for sr in seed_runs]
        s40 = [sr["test"]["fixed40"][r] for sr in seed_runs]
        e20 = [sr["ext"]["fixed20"][r] for sr in seed_runs]
        e40 = [sr["ext"]["fixed40"][r] for sr in seed_runs]
        lines.append(f"{r} & {fmt_ms(s20)} & {fmt_ms(s40)} & {fmt_ms(e20)} & {fmt_ms(e40)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open("tables/tab_fixed.tex", "w") as f:
        f.write("\n".join(lines) + "\n")

    # 4. tab_auroc.tex
    lines = [
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Router & Source & External & $\\Delta$ (src $-$ ext) \\\\",
        "\\midrule",
    ]
    for r in ROUTERS:
        sa = [sr["test"]["aurocs"][r] for sr in seed_runs]
        ea = [sr["ext"]["aurocs"][r] for sr in seed_runs]
        da = [s - e for s, e in zip(sa, ea)]
        lines.append(f"{r} & {fmt_ms(sa)} & {fmt_ms(ea)} & {fmt_ms(da)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open("tables/tab_auroc.tex", "w") as f:
        f.write("\n".join(lines) + "\n")

    # 5. tab_gain.tex
    lines = [
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Router & Src full & Src bal. & Ext full & Ext bal. \\\\",
        "\\midrule",
    ]
    for r in ROUTERS:
        sf = [sr["test"]["gains"][r] for sr in seed_runs]
        sb = [sr["test"]["bal_gains"][r] for sr in seed_runs]
        ef = [sr["ext"]["gains"][r] for sr in seed_runs]
        eb = [sr["ext"]["bal_gains"][r] for sr in seed_runs]
        lines.append(f"{r} & {fmt_ms(sf)} & {fmt_ms(sb)} & {fmt_ms(ef)} & {fmt_ms(eb)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open("tables/tab_gain.tex", "w") as f:
        f.write("\n".join(lines) + "\n")

    # 6. tab_abl.tex
    abl_order = [
        "Full (ViT-S, meta, TS)",
        "ViT-B encoder",
        "No meta (Stage 1)",
        "No meta (Stage 2)",
        "No temperature scaling",
    ]
    lines = [
        "\\begin{tabular}{lcc}",
        "\\toprule",
        "Configuration & Ext BAcc (30\\%) & $G_{\\mathrm{R1}}$ (ext) \\\\",
        "\\midrule",
    ]
    for cfg in abl_order:
        vals = [sr["ablations"][cfg] for sr in seed_runs if cfg in sr["ablations"]]
        if vals:
            b30s = [v[0] for v in vals]
            gs = [v[1] for v in vals]
            lines.append(f"{cfg} & {fmt_ms(b30s)} & {fmt_ms(gs)} \\\\")
        else:
            lines.append(f"{cfg} & -- & -- \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open("tables/tab_abl.tex", "w") as f:
        f.write("\n".join(lines) + "\n")


def write_figures(seed_runs, costs):
    os.makedirs("figs", exist_ok=True)
    c1, c2 = costs["s1"]["gflops"], costs["s2_vits"]["gflops"]
    xg = c1 + P_GRID * c2

    colors = {
        "R1": "#1f77b4", "R2": "#ff7f0e", "R3": "#2ca02c",
        "R4": "#d62728", "R5": "#9467bd", "R6": "#8c564b",
        "Random": "#7f7f7f", "Oracle": "#000000",
    }
    styles = {"Random": "--", "Oracle": ":"}

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=False)
    for ax, sp, title in [(axes[0], "test", "Source Test (ISIC 2019)"), (axes[1], "ext", "External (PAD-UFES-20)")]:
        for key in ROUTERS + ["Random", "Oracle"]:
            if key == "Random":
                arr = np.array([sr[sp]["rand_curve"] for sr in seed_runs])
            elif key == "Oracle":
                arr = np.array([sr[sp]["ora_curve"] for sr in seed_runs])
            else:
                arr = np.array([sr[sp]["curves"][key] for sr in seed_runs])
            mu = arr.mean(axis=0)
            sd = arr.std(axis=0, ddof=1) if len(arr) > 1 else np.zeros_like(mu)
            ls = styles.get(key, "-")
            ax.plot(xg, mu, label=key, color=colors[key], linestyle=ls, linewidth=1.6)
            if len(arr) > 1 and key not in ("Random", "Oracle"):
                ax.fill_between(xg, mu - sd, mu + sd, color=colors[key], alpha=0.12)

        s1_m = np.mean([sr[sp]["s1"]["bacc"] for sr in seed_runs])
        s2_m = np.mean([sr[sp]["s2"]["bacc"] for sr in seed_runs])
        ax.scatter([c1], [s1_m], color="navy", marker="o", s=45, zorder=5, label="S1 alone")
        ax.scatter([c1 + c2], [s2_m], color="darkred", marker="s", s=45, zorder=5, label="S2 alone")
        ax.set_title(title)
        ax.set_xlabel("Expected GFLOPs per image")
        ax.set_ylabel("Balanced Accuracy")
        ax.grid(alpha=0.25)

        sec = ax.secondary_xaxis("top", functions=(lambda x: 100.0 * (x - c1) / c2, lambda p: c1 + (p / 100.0) * c2))
        sec.set_xlabel("Escalation rate (%)")

    axes[1].legend(loc="best", fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig("figs/fig1_tradeoff.pdf")
    plt.close(fig)

    # Fig 2: Metadata availability sweep at 30% escalation
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=False)
    lvls = [0, 1, 2, 3]
    for ax, sp, title in [(axes[0], "test", "Source Test (30% esc.)"), (axes[1], "ext", "External PAD (30% esc.)")]:
        for key in ["R1", "R2", "R6", "R4", "Random"]:
            arr = np.array([sr[sp]["meta_lvl"][key] for sr in seed_runs])
            mu = arr.mean(axis=0)
            sd = arr.std(axis=0, ddof=1) if len(arr) > 1 else np.zeros_like(mu)
            ls = "--" if key == "Random" else "-"
            ax.errorbar(lvls, mu, yerr=sd if len(arr) > 1 else None, marker="o", capsize=3,
                        label=key, color=colors[key], linestyle=ls, linewidth=1.6)
        ax.set_xticks(lvls)
        ax.set_xticklabels(["0/3", "1/3", "2/3", "3/3"])
        ax.set_xlabel("Available metadata fields")
        ax.set_ylabel("Balanced Accuracy")
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[1].legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig("figs/fig2_metadata.pdf")
    plt.close(fig)


def write_macros_and_summary(seed_runs, costs, src_df, ext_df, boot_src, boot_ext):
    n_seeds = len(seed_runs)
    c1, c2 = costs["s1"]["gflops"], costs["s2_vits"]["gflops"]

    def m(fn):
        return float(np.mean([fn(sr) for sr in seed_runs]))

    def sd(fn):
        vals = [fn(sr) for sr in seed_runs]
        return float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    mean_g_src = {r: m(lambda sr, rr=r: sr["test"]["gains"][rr]) for r in ROUTERS}
    mean_g_ext = {r: m(lambda sr, rr=r: sr["ext"]["gains"][rr]) for r in ROUTERS}
    best_src = max(ROUTERS, key=lambda r: mean_g_src[r])
    best_ext = max(ROUTERS, key=lambda r: mean_g_ext[r])

    # Smallest escalation rate where best_src mean curve is within 0.01 of Stage 2 mean BAcc
    s2_src_mean = m(lambda sr: sr["test"]["s2"]["bacc"])
    best_curve = np.mean([sr["test"]["curves"][best_src] for sr in seed_runs], axis=0)
    idx_w = np.where(best_curve >= s2_src_mean - 0.01)[0]
    p_within = float(P_GRID[idx_w[0]]) if len(idx_w) else 1.0
    saving = max(0.0, 1.0 - p_within - c1 / c2)

    # Residual degradation (balanced vs full mean delta(G) over R1-R4)
    full_deltas = [mean_g_src[r] - mean_g_ext[r] for r in ["R1", "R2", "R3", "R4"]]
    bal_deltas = [
        m(lambda sr, rr=r: sr["test"]["bal_gains"][rr]) - m(lambda sr, rr=r: sr["ext"]["bal_gains"][rr])
        for r in ["R1", "R2", "R3", "R4"]
    ]
    denom = float(np.mean(full_deltas))
    numer = float(np.mean(bal_deltas))
    if denom <= 0.01:
        residual_tex = "\\todo{undefined}"
        residual_txt = f"undefined (full mean Delta(G) = {denom:.4f} <= 0.01)"
    else:
        pct = int(round(100.0 * numer / denom))
        residual_tex = f"{pct}\\%"
        residual_txt = f"{pct}% ({numer:.4f} / {denom:.4f})"

    n_ext_mel = int((ext_df["label"] == "MEL").sum())
    n_pat = int(ext_df["group"].nunique())

    hw_parts = [p.strip() for p in costs["hardware"].split("|")]
    hw_tex = f"{hw_parts[0]}, {costs.get('threads', 4)} threads, batch size 1, PyTorch {costs.get('torch_version', '')}"
    macros = {
        "rSOneGF": f"{c1:.3f}",
        "rSTwoGF": f"{c2:.2f}",
        "rSOneParams": f"{costs['s1']['params_m']:.2f}",
        "rSTwoParams": f"{costs['s2_vits']['params_m']:.2f}",
        "rHardware": tex_esc(hw_tex),
        "rNSeeds": str(n_seeds),
        "rNSrc": f"{len(src_df):,}".replace(",", "{,}"),
        "rNExt": f"{len(ext_df):,}".replace(",", "{,}"),
        "rNPat": f"{n_pat:,}".replace(",", "{,}"),
        "rBAccSrcOne": f"{m(lambda sr: sr['test']['s1']['bacc']):.3f}",
        "rBAccSrcTwo": f"{m(lambda sr: sr['test']['s2']['bacc']):.3f}",
        "rBAccExtOne": f"{m(lambda sr: sr['ext']['s1']['bacc']):.3f}",
        "rBAccExtTwo": f"{m(lambda sr: sr['ext']['s2']['bacc']):.3f}",
        "rEscWithin": f"{int(round(p_within * 100))}\\%",
        "rSaving": f"{int(round(saving * 100))}\\%",
        "rBestSrc": ROUTER_LABELS[best_src],
        "rBestExt": ROUTER_LABELS[best_ext],
        "rGainOneSrc": f"{mean_g_src['R1']:.3f}",
        "rGainOneExt": f"{mean_g_ext['R1']:.3f}",
        "rGainThreeSrc": f"{mean_g_src['R3']:.3f}",
        "rGainThreeExt": f"{mean_g_ext['R3']:.3f}",
        "rGainFourSrc": f"{mean_g_src['R4']:.3f}",
        "rGainFourExt": f"{mean_g_ext['R4']:.3f}",
        "rAurocOneSrc": f"{m(lambda sr: sr['test']['aurocs']['R1']):.3f}",
        "rAurocOneExt": f"{m(lambda sr: sr['ext']['aurocs']['R1']):.3f}",
        "rAurocFourExt": f"{m(lambda sr: sr['ext']['aurocs']['R4']):.3f}",
        "rExtMel": str(n_ext_mel),
        "rResidual": residual_tex,
    }
    with open("results_macros.tex", "w") as f:
        for k, v in macros.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

    # Build results_summary.md
    lines = [
        f"# Cascade Results Summary ({n_seeds} seed(s): {[sr['seed'] for sr in seed_runs]})",
        "",
        "## Hardware & Compute Costs",
        f"- Hardware: {costs['hardware']}",
        f"- FLOP convention: fvcore (1 multiply-add = 1 FLOP)",
        f"- Stage 1 (MobileNetV3-S): {costs['s1']['params_m']:.4f}M params, {c1:.4f} GFLOPs, {costs['s1']['ms']:.3f} ms",
        f"- Stage 2 (DINOv2 ViT-S/14): {costs['s2_vits']['params_m']:.4f}M params, {c2:.4f} GFLOPs, {costs['s2_vits']['ms']:.3f} ms",
        f"- Stage 2 (DINOv2 ViT-B/14): {costs['s2_vitb']['params_m']:.4f}M params, {costs['s2_vitb']['gflops']:.4f} GFLOPs, {costs['s2_vitb']['ms']:.3f} ms",
        "",
        "## Per-Seed Key Numbers",
    ]
    for sr in seed_runs:
        s = sr["seed"]
        lines.append(
            f"- Seed {s} (T*={sr['T_star']:.3f}, q_hat={sr['q_hat']:.3f}, k={sr['best_k']}): "
            f"Src S1 BAcc={sr['test']['s1']['bacc']:.4f} MF1={sr['test']['s1']['mf1']:.4f} ECE={sr['test']['s1']['ece']:.4f} MEL={sr['test']['s1']['mel']:.4f} | "
            f"Src S2 BAcc={sr['test']['s2']['bacc']:.4f} MF1={sr['test']['s2']['mf1']:.4f} ECE={sr['test']['s2']['ece']:.4f} MEL={sr['test']['s2']['mel']:.4f}"
        )
        lines.append(
            f"  Ext S1 BAcc={sr['ext']['s1']['bacc']:.4f} MF1={sr['ext']['s1']['mf1']:.4f} ECE={sr['ext']['s1']['ece']:.4f} MEL={sr['ext']['s1']['mel']:.4f} | "
            f"Ext S2 BAcc={sr['ext']['s2']['bacc']:.4f} MF1={sr['ext']['s2']['mf1']:.4f} ECE={sr['ext']['s2']['ece']:.4f} MEL={sr['ext']['s2']['mel']:.4f}"
        )
        lines.append("  G_src: " + ", ".join(f"{r}={sr['test']['gains'][r]:.3f}" for r in ROUTERS))
        lines.append("  G_ext: " + ", ".join(f"{r}={sr['ext']['gains'][r]:.3f}" for r in ROUTERS))
        lines.append("  AUROC_src: " + ", ".join(f"{r}={sr['test']['aurocs'][r]:.3f}" for r in ROUTERS))
        lines.append("  AUROC_ext: " + ", ".join(f"{r}={sr['ext']['aurocs'][r]:.3f}" for r in ROUTERS))

    lines += ["", "## Aggregated Metrics (Mean +/- Std) & 95% Bootstrap CIs (500 resamples)"]
    for sp, label in [("test", "Source Test"), ("ext", "External (PAD-UFES-20)")]:
        for st in ["s1", "s2"]:
            lines.append(
                f"- {label} {st.upper()}: BAcc={m(lambda sr: sr[sp][st]['bacc']):.4f}±{sd(lambda sr: sr[sp][st]['bacc']):.4f}, "
                f"MF1={m(lambda sr: sr[sp][st]['mf1']):.4f}±{sd(lambda sr: sr[sp][st]['mf1']):.4f}, "
                f"ECE={m(lambda sr: sr[sp][st]['ece']):.4f}±{sd(lambda sr: sr[sp][st]['ece']):.4f}, "
                f"MEL_sens={m(lambda sr: sr[sp][st]['mel']):.4f}±{sd(lambda sr: sr[sp][st]['mel']):.4f}"
            )
    g_ci_src, a_ci_src = boot_src
    g_ci_ext, a_ci_ext = boot_ext
    for r in ROUTERS:
        gs = [sr["test"]["gains"][r] for sr in seed_runs]
        ge = [sr["ext"]["gains"][r] for sr in seed_runs]
        aus = [sr["test"]["aurocs"][r] for sr in seed_runs]
        aue = [sr["ext"]["aurocs"][r] for sr in seed_runs]
        lines.append(
            f"- {r}: G_src={np.mean(gs):.3f}±{sd(lambda sr, rr=r: sr['test']['gains'][rr]):.3f} (95% CI [{g_ci_src[r][0]:.3f}, {g_ci_src[r][1]:.3f}]), "
            f"G_ext={np.mean(ge):.3f}±{sd(lambda sr, rr=r: sr['ext']['gains'][rr]):.3f} (95% CI [{g_ci_ext[r][0]:.3f}, {g_ci_ext[r][1]:.3f}]), "
            f"AUROC_src={np.mean(aus):.3f} (CI [{a_ci_src[r][0]:.3f}, {a_ci_src[r][1]:.3f}]), "
            f"AUROC_ext={np.mean(aue):.3f} (CI [{a_ci_ext[r][0]:.3f}, {a_ci_ext[r][1]:.3f}])"
        )

    lines.append(f"- Prevalence residual degradation: {residual_txt}")
    lines.append(f"- Best source router: {ROUTER_LABELS[best_src]}, within 0.01 of S2 at p={p_within:.2f} (saving={saving:.2%})")
    lines.append(f"- Best external router: {ROUTER_LABELS[best_ext]}")

    # Stage 2 - Stage 1, oracle headroom, and accuracy at matched compute (25% / 50% of C2)
    p25 = max(0.0, 0.25 - c1 / c2)
    p50 = max(0.0, 0.50 - c1 / c2)
    lines += ["", "## Stage Gap, Oracle Headroom & Matched Compute"]
    for sp, label, best_r in [("test", "Source Test", best_src), ("ext", "External (PAD-UFES-20)", best_ext)]:
        diffs_s21 = [sr[sp]["s2"]["bacc"] - sr[sp]["s1"]["bacc"] for sr in seed_runs]
        oras = [
            float(balanced_accuracy_score(sr[sp]["y"], np.where((sr[sp]["y2"] == sr[sp]["y"]) & (sr[sp]["y1"] != sr[sp]["y"]), sr[sp]["y2"], sr[sp]["y1"])))
            for sr in seed_runs
        ]
        heads = [o - max(sr[sp]["s1"]["bacc"], sr[sp]["s2"]["bacc"]) for o, sr in zip(oras, seed_runs)]
        b25 = [fixed_esc_bacc(sr[sp]["scores"][best_r], sr[sp]["y"], sr[sp]["y1"], sr[sp]["y2"], p25, seed=sr["seed"]) for sr in seed_runs]
        b50 = [fixed_esc_bacc(sr[sp]["scores"][best_r], sr[sp]["y"], sr[sp]["y1"], sr[sp]["y2"], p50, seed=sr["seed"]) for sr in seed_runs]
        s_line = (
            f"- {label}: S2-S1={np.mean(diffs_s21):+.4f}±{np.std(diffs_s21, ddof=1) if n_seeds>1 else 0.0:.4f}, "
            f"Oracle={np.mean(oras):.4f}±{np.std(oras, ddof=1) if n_seeds>1 else 0.0:.4f}, "
            f"Headroom={np.mean(heads):+.4f}±{np.std(heads, ddof=1) if n_seeds>1 else 0.0:.4f} | "
            f"Matched compute ({best_r}): @25%C2 (p={p25:.3f})={np.mean(b25):.4f}, @50%C2 (p={p50:.3f})={np.mean(b50):.4f}"
        )
        print(s_line)
        lines.append(s_line)

    # Paired comparisons & supplementary Wilcoxon
    lines += ["", "## Paired Router Comparisons (Supplementary Wilcoxon)"]
    lines.append(f"Note: With N={n_seeds} seeds, the smallest possible two-sided exact Wilcoxon p-value is 2*(0.5^{n_seeds})={2*(0.5**n_seeds):.4f} (with N=5, p>=0.0625, so it cannot reach 0.05; paired differences and CIs are primary).")
    for a, b, sp in [("R3", "R1", "test"), ("R4", "R1", "ext"), ("R3", "R1", "ext"), ("R6", "R1", "ext")]:
        diffs = [sr[sp]["gains"][a] - sr[sp]["gains"][b] for sr in seed_runs]
        if n_seeds >= 2 and any(abs(d) > 0 for d in diffs):
            _, pval = wilcoxon(diffs, alternative="two-sided")
            p_str = f"{pval:.4f}"
        else:
            p_str = "n/a (need >=2 seeds)"
        lines.append(f"- {sp} G({a}) - G({b}): mean={np.mean(diffs):.4f}±{np.std(diffs, ddof=1) if n_seeds>1 else 0.0:.4f}, exact Wilcoxon p={p_str}")

    # Metadata sweep summary
    lines += ["", "## Metadata Sweep at 30% Escalation (BAcc across 0/1/2/3 fields)"]
    for sp, label in [("test", "Source"), ("ext", "External")]:
        for key in ["R1", "R2", "R6", "R4", "Random"]:
            arr = np.mean([sr[sp]["meta_lvl"][key] for sr in seed_runs], axis=0)
            lines.append(f"- {label} {key}: " + ", ".join(f"{l}/3={arr[l]:.4f}" for l in range(4)))

    # Ablations summary
    lines += ["", "## Ablations (External 30% Escalation BAcc, G_R1)"]
    all_abls = sorted({k for sr in seed_runs for k in sr["ablations"]})
    for cfg in all_abls:
        vals = [sr["ablations"][cfg] for sr in seed_runs if cfg in sr["ablations"]]
        b30m = float(np.mean([v[0] for v in vals]))
        gm = float(np.mean([v[1] for v in vals]))
        lines.append(f"- {cfg} (n={len(vals)}/{n_seeds} seeds): Ext BAcc@30%={b30m:.4f}, G_R1={gm:.3f}")

    # Hypothesis evaluations (factual)
    s1_src_m = m(lambda sr: sr["test"]["s1"]["bacc"])
    s2_src_m = m(lambda sr: sr["test"]["s2"]["bacc"])
    s1_ext_m = m(lambda sr: sr["ext"]["s1"]["bacc"])
    s2_ext_m = m(lambda sr: sr["ext"]["s2"]["bacc"])
    if s2_src_m <= s1_src_m + 0.01:
        h1_verdict = "mixed / caveat"
    elif p_within <= 0.50 and mean_g_src[best_src] > 0.10:
        h1_verdict = "supported"
    else:
        h1_verdict = "not supported"

    au1_s = m(lambda sr: sr["test"]["aurocs"]["R1"])
    au1_e = m(lambda sr: sr["ext"]["aurocs"]["R1"])
    au4_s = m(lambda sr: sr["test"]["aurocs"]["R4"])
    au4_e = m(lambda sr: sr["ext"]["aurocs"]["R4"])
    h2_verdict = (
        "supported"
        if (au1_s - au1_e > 0.02 and (mean_g_ext["R3"] > mean_g_ext["R1"] or mean_g_ext["R4"] > mean_g_ext["R1"]))
        else "not supported" if (au4_e < au1_e and mean_g_ext["R4"] <= mean_g_ext["R1"] and mean_g_ext["R3"] <= mean_g_ext["R1"])
        else "mixed"
    )

    r6_ext0 = float(np.mean([sr["ext"]["meta_lvl"]["R6"][0] for sr in seed_runs]))
    r1_ext0 = float(np.mean([sr["ext"]["meta_lvl"]["R1"][0] for sr in seed_runs]))
    r2_ext0 = float(np.mean([sr["ext"]["meta_lvl"]["R2"][0] for sr in seed_runs]))
    r6_src0 = float(np.mean([sr["test"]["meta_lvl"]["R6"][0] for sr in seed_runs]))
    r1_src0 = float(np.mean([sr["test"]["meta_lvl"]["R1"][0] for sr in seed_runs]))
    r2_src0 = float(np.mean([sr["test"]["meta_lvl"]["R2"][0] for sr in seed_runs]))
    h3_verdict = (
        "supported" if (r6_src0 > max(r1_src0, r2_src0) and r6_ext0 > max(r1_ext0, r2_ext0))
        else "mixed" if (r6_src0 > max(r1_src0, r2_src0) or r6_ext0 > max(r1_ext0, r2_ext0))
        else "not supported"
    )

    lines += [
        "",
        "## Hypothesis Checks",
        f"- **H1 ({h1_verdict}):** On source test, Stage 1 achieved BAcc {s1_src_m:.3f} vs Stage 2 (frozen DINOv2 ViT-S/14) {s2_src_m:.3f}; best source router {ROUTER_LABELS[best_src]} reached within 0.01 of Stage 2 at p={p_within:.0%} escalation (compute saving {saving:.0%}), with G_src={mean_g_src[best_src]:.3f} (R1={mean_g_src['R1']:.3f}, R3={mean_g_src['R3']:.3f}, R4={mean_g_src['R4']:.3f}).",
        f"- **H2 ({h2_verdict}):** R1 error-detection AUROC shifted from {au1_s:.3f} (source) to {au1_e:.3f} (external), while R4 shifted from {au4_s:.3f} to {au4_e:.3f}. External normalized gains were R1={mean_g_ext['R1']:.3f}, R3={mean_g_ext['R3']:.3f}, R4={mean_g_ext['R4']:.3f} (best external router: {ROUTER_LABELS[best_ext]}).",
        f"- **H3 ({h3_verdict}):** At 0/3 available metadata fields (30% escalation), R6 achieved BAcc {r6_src0:.4f} (source) and {r6_ext0:.4f} (external), compared with R1 ({r1_src0:.4f} / {r1_ext0:.4f}) and R2 ({r2_src0:.4f} / {r2_ext0:.4f}).",
    ]

    with open("results_summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    with open("costs.json") as f:
        costs = json.load(f)
    seeds = discover_seeds()
    assert seeds, "No completed seeds found in runs/seed*/"
    print("Found seeds:", seeds)

    seed_runs = [run_seed(s) for s in seeds]
    src_df = pd.read_csv(f"source_split_seed{seeds[0]}.csv")
    ext_df = pd.read_csv("external.csv")

    print("Bootstrapping 95% CIs (500 resamples)...")
    boot_src = bootstrap_ci(seed_runs, "test", n_boot=500, seed=42)
    boot_ext = bootstrap_ci(seed_runs, "ext", n_boot=500, seed=43)

    write_tables(seed_runs, costs, src_df, ext_df)
    write_figures(seed_runs, costs)
    write_macros_and_summary(seed_runs, costs, src_df, ext_df, boot_src, boot_ext)
    print("Wrote results_macros.tex, tables/*.tex, figs/*.pdf, results_summary.md")


if __name__ == "__main__":
    main()
