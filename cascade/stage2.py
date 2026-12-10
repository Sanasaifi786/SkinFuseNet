"""stage2.py -- frozen DINOv2 features (cached once) + trainable MLP head.

Defaults reproduce v1 exactly. Extra flags support v2 locked recipe (last4/last4_patch
features, standardization, hidden=512, dropout, logit-adjusted loss, cosine schedule).
"""
import argparse, os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader
from common import *


def _extract_vec(model, x, feat_mode):
    if feat_mode == "cls":
        return model(x)
    if feat_mode == "last4":
        inter = model.get_intermediate_layers(x, n=4, return_class_token=True, norm=True)
        return torch.cat([cls for _, cls in inter], dim=1)
    if feat_mode == "last4_patch":
        inter = model.get_intermediate_layers(x, n=4, return_class_token=True, norm=True)
        return torch.cat([cls for _, cls in inter] + [inter[-1][0].mean(1)], dim=1)
    raise ValueError(f"Unknown feat_mode: {feat_mode}")


def _feat_path(arch, feat_mode, split_name):
    if feat_mode == "cls":
        return os.path.join(FEATS_DIR, f"feats_{arch}_{split_name}.npy")
    return os.path.join(FEATS_DIR, f"feats_{arch}_{feat_mode}_{split_name}.npy")


def _load_feats(arch, feat_mode, split_name):
    p = _feat_path(arch, feat_mode, split_name)
    if os.path.exists(p):
        return np.load(p)
    if feat_mode == "last4_patch":
        dim = 384 if arch == "vits14" else 768
        fl4 = np.load(os.path.join(FEATS_DIR, f"feats_{arch}_last4_{split_name}.npy"))
        fcp = np.load(os.path.join(FEATS_DIR, f"feats_{arch}_cls_patch_{split_name}.npy"))[:, dim:]
        arr = np.concatenate([fl4, fcp], axis=1)
        np.save(p, arr)
        return arr
    raise FileNotFoundError(p)


@torch.no_grad()
def extract(arch, feat_mode="cls", split="both"):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = torch.hub.load("facebookresearch/dinov2", f"dinov2_{arch}").to(dev).eval()
    targets = [("source", "source_split_seed0.csv"), ("ext", "external.csv")]
    if split != "both":
        targets = [t for t in targets if t[0] == split]
    os.makedirs(FEATS_DIR, exist_ok=True)
    for name, csv in targets:
        df = pd.read_csv(csv)
        ds = LesionDS(df)
        feats = []
        for x, *_ in DataLoader(ds, batch_size=64, num_workers=0):
            with torch.autocast("cuda", enabled=dev == "cuda"):
                feats.append(_extract_vec(model, x.to(dev), feat_mode).float().cpu())
        out_p = _feat_path(arch, feat_mode, name)
        np.save(out_p, torch.cat(feats).numpy())
        print(name, "done ->", out_p, feats[0].shape[1])


def predict(head, f, m, a, combo, dev, bs=1024):
    head.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(f), bs):
            ai = a[i:i + bs].to(dev) * combo_to_tensor(combo, len(a[i:i + bs]), dev)
            out.append(head(f[i:i + bs].to(dev), m[i:i + bs].to(dev), ai).cpu())
    return torch.cat(out).numpy()


def train(arch, seed, no_meta, epochs=50, bs=64, feat_mode="cls", hidden=256, dropout=0.3,
          lr=1e-3, wd=1e-4, loss_mode="inv", std_feat=False, patience=5, ls=0.0):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    src = pd.read_csv(f"source_split_seed{seed}.csv"); ext = pd.read_csv("external.csv")
    Fs = torch.from_numpy(_load_feats(arch, feat_mode, "source").copy())
    Fe = torch.from_numpy(_load_feats(arch, feat_mode, "ext").copy())
    ms, as_ = map(torch.from_numpy, encode_meta(src)); me, ae = map(torch.from_numpy, encode_meta(ext))
    ys = torch.from_numpy(src["label"].map(CLASS_TO_ID).values.copy()).long()
    idx = {s: np.where(src["split"] == s)[0] for s in ["train", "val", "cal", "test"]}

    head = Stage2Head(Fs.shape[1], use_meta=not no_meta, hidden=hidden, dropout=dropout, std_feat=std_feat).to(dev)
    if std_feat:
        ftr = Fs[idx["train"]]
        head.feat_mu.copy_(ftr.mean(0, keepdim=True).to(dev))
        head.feat_sd.copy_(ftr.std(0, keepdim=True).clamp(min=1e-6).to(dev))

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if patience > 5 else None

    tr = idx["train"]
    cnt = np.bincount(ys[tr].numpy(), minlength=K).astype(float)
    priors = torch.tensor(np.log(cnt / cnt.sum()), dtype=torch.float32, device=dev)
    if loss_mode == "logit_adj":
        crit = nn.CrossEntropyLoss(label_smoothing=ls)
    else:
        crit = nn.CrossEntropyLoss(weight=class_weights(ys[tr].numpy(), mode=loss_mode).to(dev), label_smoothing=ls)

    best, bad, state = -1.0, 0, None
    for ep in range(epochs):
        head.train(); perm = np.random.permutation(tr)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            f, m, a, y = Fs[b].to(dev), ms[b].to(dev), as_[b].to(dev), ys[b].to(dev)
            lo = head(f, m, train_mask(a))
            if loss_mode == "logit_adj":
                lo = lo + priors[None, :]
            loss = crit(lo, y)
            opt.zero_grad(); loss.backward(); opt.step()
        if sched is not None:
            sched.step()
        v = idx["val"]
        bacc = balanced_accuracy_score(ys[v].numpy(), predict(head, Fs[v], ms[v], as_[v], "111", dev).argmax(1))
        if bacc > best:
            best, bad = bacc, 0; state = {k: x.clone() for k, x in head.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    head.load_state_dict(state)
    print(f"{arch} ({feat_mode}) seed {seed} best val BAcc {best:.4f}")
    os.makedirs(f"runs/seed{seed}", exist_ok=True)
    torch.save(head.state_dict(), f"runs/seed{seed}/stage2_{arch}{'_nometa' if no_meta else ''}.pt")

    out = {}
    for name in ["val", "cal", "test"]:
        i = idx[name]; out[f"{name}_y"] = ys[i].numpy()
        for combo in MASK_COMBOS:
            out[f"{name}_{combo}_logits"] = predict(head, Fs[i], ms[i], as_[i], combo, dev)
    out["ext_y"] = ext["label"].map(CLASS_TO_ID).values
    for combo in MASK_COMBOS:
        out[f"ext_{combo}_logits"] = predict(head, Fe, me, ae, combo, dev)
    tag = f"stage2_{arch}" + ("_nometa" if no_meta else "")
    np.savez_compressed(f"runs/seed{seed}/{tag}.npz", **out)
    print("saved", tag)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "train"])
    ap.add_argument("--arch", default="vits14", choices=["vits14", "vitb14"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_meta", action="store_true")
    ap.add_argument("--feat_mode", default="cls", choices=["cls", "last4", "last4_patch"])
    ap.add_argument("--split", default="both", choices=["both", "source", "ext"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--loss_mode", default="inv", choices=["inv", "sqrt", "logit_adj", "none"])
    ap.add_argument("--std_feat", action="store_true")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--ls", type=float, default=0.0)
    a = ap.parse_args()
    if a.cmd == "extract":
        extract(a.arch, a.feat_mode, a.split)
    else:
        train(a.arch, a.seed, a.no_meta, a.epochs, a.bs, a.feat_mode, a.hidden, a.dropout,
              a.lr, a.wd, a.loss_mode, a.std_feat, a.patience, a.ls)
