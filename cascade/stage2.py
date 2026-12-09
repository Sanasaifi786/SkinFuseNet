"""stage2.py -- frozen DINOv2 features (cached once) + trainable MLP head.

# 1) cache features once per encoder (independent of seed / split):
python stage2.py extract --arch vits14
python stage2.py extract --arch vitb14      # ablation

# 2) train head per seed:
python stage2.py train --arch vits14 --seed 0
python stage2.py train --arch vits14 --seed 0 --no_meta   # ablation
python stage2.py train --arch vitb14 --seed 0             # ablation

Outputs runs/seed{S}/stage2_{arch}{_nometa}.npz  (logits for val/cal/test/ext x 8 masks).
"""
import argparse, os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader
from common import *


@torch.no_grad()
def extract(arch):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = torch.hub.load("facebookresearch/dinov2", f"dinov2_{arch}").to(dev).eval()
    for name, csv in [("source", "source_split_seed0.csv"), ("ext", "external.csv")]:
        df = pd.read_csv(csv)
        ds = LesionDS(df)          # eval transform, same row order as the csv
        feats = []
        for x, *_ in DataLoader(ds, batch_size=64, num_workers=0):
            with torch.autocast("cuda", enabled=dev == "cuda"):
                feats.append(model(x.to(dev)).float().cpu())   # CLS token (normed)
        np.save(f"feats_{arch}_{name}.npy", torch.cat(feats).numpy())
        print(name, "done")


def predict(head, f, m, a, combo, dev, bs=1024):
    head.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(f), bs):
            ai = a[i:i + bs].to(dev) * combo_to_tensor(combo, len(a[i:i + bs]), dev)
            out.append(head(f[i:i + bs].to(dev), m[i:i + bs].to(dev), ai).cpu())
    return torch.cat(out).numpy()


def train(arch, seed, no_meta, epochs=50, bs=64):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    src = pd.read_csv(f"source_split_seed{seed}.csv"); ext = pd.read_csv("external.csv")
    Fs = torch.from_numpy(np.load(f"feats_{arch}_source.npy")); Fe = torch.from_numpy(np.load(f"feats_{arch}_ext.npy"))
    ms, as_ = map(torch.from_numpy, encode_meta(src)); me, ae = map(torch.from_numpy, encode_meta(ext))
    ys = torch.from_numpy(src["label"].map(CLASS_TO_ID).values)
    idx = {s: np.where(src["split"] == s)[0] for s in ["train", "val", "cal", "test"]}

    head = Stage2Head(Fs.shape[1], use_meta=not no_meta).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(weight=class_weights(ys[idx["train"]].numpy()).to(dev))
    tr = idx["train"]; best, bad, state = -1, 0, None
    for ep in range(epochs):
        head.train(); perm = np.random.permutation(tr)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            f, m, a, y = Fs[b].to(dev), ms[b].to(dev), as_[b].to(dev), ys[b].to(dev)
            loss = crit(head(f, m, train_mask(a)), y)
            opt.zero_grad(); loss.backward(); opt.step()
        v = idx["val"]
        bacc = balanced_accuracy_score(ys[v].numpy(), predict(head, Fs[v], ms[v], as_[v], "111", dev).argmax(1))
        if bacc > best:
            best, bad = bacc, 0; state = {k: x.clone() for k, x in head.state_dict().items()}
        else:
            bad += 1
            if bad >= 5:
                break
    head.load_state_dict(state)
    print(f"{arch} seed {seed} best val BAcc {best:.4f}")
    os.makedirs(f"runs/seed{seed}", exist_ok=True)
    torch.save(head.state_dict(), f"runs/seed{seed}/stage2_{arch}{'_nometa' if no_meta else ''}.pt")  # for the web app

    out = {}
    for name in ["val", "cal", "test"]:
        i = idx[name]; out[f"{name}_y"] = ys[i].numpy()
        for combo in MASK_COMBOS:
            out[f"{name}_{combo}_logits"] = predict(head, Fs[i], ms[i], as_[i], combo, dev)
    out["ext_y"] = ext["label"].map(CLASS_TO_ID).values
    for combo in MASK_COMBOS:
        out[f"ext_{combo}_logits"] = predict(head, Fe, me, ae, combo, dev)
    os.makedirs(f"runs/seed{seed}", exist_ok=True)
    tag = f"stage2_{arch}" + ("_nometa" if no_meta else "")
    np.savez_compressed(f"runs/seed{seed}/{tag}.npz", **out)
    print("saved", tag)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "train"])
    ap.add_argument("--arch", default="vits14", choices=["vits14", "vitb14"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_meta", action="store_true")
    a = ap.parse_args()
    extract(a.arch) if a.cmd == "extract" else train(a.arch, a.seed, a.no_meta)
