"""export_cascade.py -- Phase 8: export seed 0 cascade artifacts (models/ + cascade_config.json).

Usage:
  python export_cascade.py --seed 0 --router auto --esc 0.30
"""
import argparse
import json
import os
import re
import shutil
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from common import AGE_MEAN, AGE_STD, CLASSES, REGIONS, encode_meta
from prep_data import ISIC_REGION, PAD_REGION
from routers import fit_aps_qhat, fit_r6, fit_temperature, l2_norm, r1_score, r2_score, r3_score


def pick_router():
    if os.path.exists("results_summary.md"):
        txt = open("results_summary.md", encoding="utf-8").read()
        m = re.search(r"Best external router:\s*(R[1-6])", txt)
        if m:
            return m.group(1)
    return "R1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--router", default="auto")
    ap.add_argument("--esc", type=float, default=0.30)
    args = ap.parse_args()

    router = pick_router() if args.router == "auto" else args.router
    src = pd.read_csv(f"source_split_seed{args.seed}.csv")
    cal_df = src[src["split"] == "cal"].reset_index(drop=True)
    _, a_cal = encode_meta(cal_df)
    s1 = np.load(f"runs/seed{args.seed}/stage1.npz")

    t_star = fit_temperature(s1["cal_111_logits"], s1["cal_y"])
    p1_cal = softmax(s1["cal_111_logits"] / t_star, axis=1)

    os.makedirs("models", exist_ok=True)
    shutil.copy2(f"runs/seed{args.seed}/stage1.pt", "models/stage1.pt")
    shutil.copy2(f"runs/seed{args.seed}/stage2_vits14.pt", "models/stage2_vits14.pt")

    region_map = {r: r for r in REGIONS}
    region_map.update(ISIC_REGION)
    region_map.update({k.lower(): v for k, v in PAD_REGION.items()})

    s2_cfg = {"feat_mode": "cls", "feat_dim": 384, "hidden": 256, "dropout": 0.3, "std_feat": False}
    if os.path.exists("final_config.json"):
        fc = json.load(open("final_config.json"))
        if "stage2" in fc:
            s2_cfg = {k: fc["stage2"][k] for k in ["feat_mode", "feat_dim", "hidden", "dropout", "std_feat"] if k in fc["stage2"]}

    cfg = {
        "seed": args.seed,
        "temperature": round(t_star, 6),
        "router": router,
        "tau_percentile": round(1.0 - args.esc, 4),
        "classes": CLASSES,
        "regions": REGIONS,
        "region_map": region_map,
        "age_norm": [AGE_MEAN, AGE_STD],
        "stage2_config": s2_cfg,
    }

    if router == "R1":
        sc_cal = r1_score(p1_cal)
    elif router == "R2":
        sc_cal = r2_score(p1_cal)
    elif router == "R3":
        q_hat = fit_aps_qhat(p1_cal, s1["cal_y"], alpha=0.10)
        cfg["q_hat"] = round(q_hat, 6)
        sc_cal = r3_score(p1_cal, q_hat)
    elif router == "R4":
        bank = l2_norm(s1["train_111_phi"]).astype(np.float32)
        nn_idx = NearestNeighbors(n_neighbors=50, metric="euclidean").fit(bank)
        d_val, _ = nn_idx.kneighbors(l2_norm(s1["val_111_phi"]))
        err_val = (s1["val_111_logits"].argmax(1) != s1["val_y"]).astype(int)
        best_k = max([5, 10, 20, 50], key=lambda k: roc_auc_score(err_val, d_val[:, :k].mean(1)))
        np.save("models/knn_bank.npy", bank)
        cfg["knn_bank_path"] = "models/knn_bank.npy"
        cfg["knn_k"] = int(best_k)
        sc_cal = nn_idx.kneighbors(l2_norm(s1["cal_111_phi"]), n_neighbors=best_k)[0].mean(1)
    elif router == "R6":
        clf = fit_r6(s1, a_cal, t_star)
        cfg["r6_coef"] = clf.coef_[0].tolist()
        cfg["r6_intercept"] = float(clf.intercept_[0])
        abar = a_cal.mean(axis=1)
        r1, r2 = r1_score(p1_cal), r2_score(p1_cal)
        sc_cal = clf.predict_proba(np.column_stack([r1, r2, abar, r1 * abar, r2 * abar]))[:, 1]
    else:
        raise ValueError(f"Router {router} export not implemented")

    cfg["tau"] = round(float(np.quantile(sc_cal, 1.0 - args.esc)), 6)
    with open("cascade_config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"Exported cascade_config.json (router={router}, tau={cfg['tau']}, T*={cfg['temperature']})")


if __name__ == "__main__":
    main()
