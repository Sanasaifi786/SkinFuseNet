"""gradcam.py -- Phase 7: Stage 1 Grad-CAM on model.features[-1] + Deletion/Insertion AUC.

Usage:
  python gradcam.py --seed 0 --router auto
"""
import argparse
import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from scipy.special import softmax
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from common import CLASSES, MEAN, STD, LesionDS, Stage1, cache_path, encode_meta
from routers import fit_aps_qhat, fit_r5, fit_r6, fit_temperature, l2_norm, r1_score, r2_score, r3_score

TRAPZ = getattr(np, "trapezoid", None) or np.trapz


def pick_router_from_summary():
    if os.path.exists("results_summary.md"):
        txt = open("results_summary.md", encoding="utf-8").read()
        m = re.search(r"Best external router:\s*(R[1-6])", txt)
        if m:
            return m.group(1)
    return "R1"


def compute_router_scores(seed, router):
    src = pd.read_csv(f"source_split_seed{seed}.csv")
    ext = pd.read_csv("external.csv")
    s1 = np.load(f"runs/seed{seed}/stage1.npz")
    s2 = np.load(f"runs/seed{seed}/stage2_vits14.npz")
    parts = {sp: src[src["split"] == sp].reset_index(drop=True) for sp in ["val", "cal", "test"]}
    _, a_cal = encode_meta(parts["cal"])
    _, a_test = encode_meta(parts["test"])
    _, a_ext = encode_meta(ext)

    t_star = fit_temperature(s1["cal_111_logits"], s1["cal_y"])
    p1_cal = softmax(s1["cal_111_logits"] / t_star, axis=1)

    if router == "R1":
        fn = lambda sp, a: r1_score(softmax(s1[f"{sp}_111_logits"] / t_star, axis=1))
    elif router == "R2":
        fn = lambda sp, a: r2_score(softmax(s1[f"{sp}_111_logits"] / t_star, axis=1))
    elif router == "R3":
        q_hat = fit_aps_qhat(p1_cal, s1["cal_y"], alpha=0.10)
        fn = lambda sp, a: r3_score(softmax(s1[f"{sp}_111_logits"] / t_star, axis=1), q_hat)
    elif router == "R4":
        bank = l2_norm(s1["train_111_phi"])
        nn_idx = NearestNeighbors(n_neighbors=50, metric="euclidean").fit(bank)
        d_val, _ = nn_idx.kneighbors(l2_norm(s1["val_111_phi"]))
        err_val = (s1["val_111_logits"].argmax(1) != s1["val_y"]).astype(int)
        best_k = max([5, 10, 20, 50], key=lambda k: roc_auc_score(err_val, d_val[:, :k].mean(1)))
        fn = lambda sp, a: nn_idx.kneighbors(l2_norm(s1[f"{sp}_111_phi"]), n_neighbors=best_k)[0].mean(1)
    elif router == "R5":
        r5_fn = fit_r5(
            r1_score(p1_cal), r2_score(p1_cal), s1["cal_111_phi"],
            s1["cal_111_logits"].argmax(1), s2["cal_111_logits"].argmax(1), s1["cal_y"], seed=seed,
        )
        def fn(sp, a):
            p1 = softmax(s1[f"{sp}_111_logits"] / t_star, axis=1)
            return r5_fn(r1_score(p1), r2_score(p1), s1[f"{sp}_111_phi"])
    elif router == "R6":
        clf = fit_r6(s1, a_cal, t_star)
        def fn(sp, a):
            p1 = softmax(s1[f"{sp}_111_logits"] / t_star, axis=1)
            abar = a.mean(axis=1)
            r1, r2 = r1_score(p1), r2_score(p1)
            return clf.predict_proba(np.column_stack([r1, r2, abar, r1 * abar, r2 * abar]))[:, 1]
    else:
        raise ValueError(f"Unknown router: {router}")

    sc_cal = fn("cal", a_cal)
    tau = float(np.quantile(sc_cal, 0.70))
    return parts["test"], ext, fn("test", a_test), fn("ext", a_ext), tau, t_star


def gradcam_map(model, x, m, a, target_cls):
    acts = []
    h = model.features[-1].register_forward_hook(lambda mod, inp, out: acts.append(out))
    model.zero_grad(set_to_none=True)
    lo, _ = model(x, m, a)
    act = acts[0]
    act.retain_grad()
    lo[0, target_cls].backward()
    h.remove()
    w = act.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * act).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().cpu().numpy()
    mx = cam.max()
    return cam / mx if mx > 1e-8 else cam


@torch.no_grad()
def del_ins_auc(model, x, m, a, cam, pred_cls, t_star, n_steps=25):
    blur = TF.gaussian_blur(x, kernel_size=21, sigma=7.0)
    order = np.argsort(-cam.reshape(-1))
    fracs = np.linspace(0.0, 1.0, n_steps + 1)
    x_flat = x.view(1, 3, -1)
    b_flat = blur.view(1, 3, -1)

    del_probs, ins_probs = [], []
    for f in fracs:
        k = int(round(f * x_flat.shape[-1]))
        idx = torch.from_numpy(order[:k]).to(x.device)

        xd = x_flat.clone()
        if k > 0:
            xd[:, :, idx] = b_flat[:, :, idx]
        pd_val = F.softmax(model(xd.view_as(x), m, a)[0] / t_star, dim=1)[0, pred_cls].item()
        del_probs.append(pd_val)

        xi = b_flat.clone()
        if k > 0:
            xi[:, :, idx] = x_flat[:, :, idx]
        pi_val = F.softmax(model(xi.view_as(x), m, a)[0] / t_star, dim=1)[0, pred_cls].item()
        ins_probs.append(pi_val)

    return float(TRAPZ(del_probs, fracs)), float(TRAPZ(ins_probs, fracs))


def denorm_img(x):
    arr = x[0].detach().cpu().permute(1, 2, 0).numpy()
    arr = arr * np.array(STD) + np.array(MEAN)
    return np.clip(arr, 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--router", default="auto")
    args = ap.parse_args()

    router = pick_router_from_summary() if args.router == "auto" else args.router
    print(f"Running Grad-CAM with seed={args.seed}, router={router} (30% escalation)")
    df_test, df_ext, sc_test, sc_ext, tau, t_star = compute_router_scores(args.seed, router)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = Stage1(use_meta=True, pretrained=False).to(dev)
    model.load_state_dict(torch.load(f"runs/seed{args.seed}/stage1.pt", map_location=dev))
    model.eval()

    rng = np.random.default_rng(42)
    stats = []
    fig, axes = plt.subplots(4, 4, figsize=(10.5, 10.5))
    row_titles = [
        "Source Escalated",
        "Source Retained",
        "External Escalated",
        "External Retained",
    ]
    row_idx = 0

    for dom_name, df_dom, sc_dom in [("Source", df_test, sc_test), ("External", df_ext, sc_ext)]:
        ds = LesionDS(df_dom, train=False)
        esc_mask = sc_dom > tau
        for grp_name, pool in [("Escalated", np.where(esc_mask)[0]), ("Retained", np.where(~esc_mask)[0])]:
            picks = rng.choice(pool, size=min(8, len(pool)), replace=False)
            d_aucs, i_aucs = [], []
            for j, idx in enumerate(picks):
                x, m, a, y = ds[int(idx)]
                xb = x.unsqueeze(0).to(dev)
                mb = m.unsqueeze(0).to(dev)
                ab = a.unsqueeze(0).to(dev)
                with torch.no_grad():
                    pred_cls = int(model(xb, mb, ab)[0].argmax(1).item())
                cam = gradcam_map(model, xb, mb, ab, pred_cls)
                da, ia = del_ins_auc(model, xb, mb, ab, cam, pred_cls, t_star, n_steps=25)
                d_aucs.append(da)
                i_aucs.append(ia)
                if j < 4:
                    ax = axes[row_idx, j]
                    ax.imshow(denorm_img(xb))
                    ax.imshow(cam, cmap="jet", alpha=0.45)
                    ax.set_title(f"T:{CLASSES[y]} P:{CLASSES[pred_cls]}", fontsize=8)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    if j == 0:
                        ax.set_ylabel(row_titles[row_idx], fontsize=9, fontweight="bold")
            stats.append((dom_name, grp_name, len(picks), float(np.mean(d_aucs)), float(np.std(d_aucs)),
                          float(np.mean(i_aucs)), float(np.std(i_aucs))))
            row_idx += 1

    os.makedirs("figs", exist_ok=True)
    fig.suptitle(f"Stage 1 Grad-CAM ({router} at 30% calibration threshold)", fontsize=11)
    fig.tight_layout()
    fig.savefig("figs/fig3_gradcam.pdf")
    plt.close(fig)
    print("Saved figs/fig3_gradcam.pdf")

    # Append/update Grad-CAM section in results_summary.md
    sec = [
        "",
        f"## Grad-CAM Deletion / Insertion AUC (seed {args.seed}, {router} @ 30% cal threshold)",
        "| Domain | Group | N | Deletion AUC (lower better) | Insertion AUC (higher better) |",
        "|---|---|---:|---:|---:|",
    ]
    for dom, grp, n, dm, ds_, im, is_ in stats:
        sec.append(f"| {dom} | {grp} | {n} | {dm:.4f} ± {ds_:.4f} | {im:.4f} ± {is_:.4f} |")
    for line in sec:
        print(line)

    if os.path.exists("results_summary.md"):
        base = open("results_summary.md", encoding="utf-8").read()
        marker = "\n## Grad-CAM Deletion / Insertion AUC"
        if marker in base:
            base = base.split(marker)[0].rstrip()
        with open("results_summary.md", "w", encoding="utf-8") as f:
            f.write(base.rstrip() + "\n" + "\n".join(sec) + "\n")


if __name__ == "__main__":
    main()
