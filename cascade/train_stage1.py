"""train_stage1.py -- fine-tune MobileNetV3-Small (+ metadata gate) and dump outputs.

python train_stage1.py --seed 0                 # full model
python train_stage1.py --seed 0 --no_meta       # ablation: no metadata in Stage 1

Dumps runs/seed{S}/stage1{_nometa}.npz with, for each of val/cal/test/ext and each of the
8 availability masks: logits and penultimate features. 'train' is dumped at full availability
(used as the kNN bank for R4).
"""
import argparse, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader
from common import *


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def infer(model, ds, dev, combo="111", bs=256, workers=4):
    model.eval()
    L, Fh = [], []
    for x, m, a, _ in DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers):
        x, m, a = x.to(dev), m.to(dev), a.to(dev)
        a = a * combo_to_tensor(combo, a.shape[0], dev)
        with torch.autocast("cuda", enabled=dev == "cuda"):
            lo, f = model(x, m, a)
        L.append(lo.float().cpu()); Fh.append(f.float().cpu())
    return torch.cat(L).numpy(), torch.cat(Fh).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no_meta", action="store_true")
    args = ap.parse_args()
    set_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tag = "stage1_nometa" if args.no_meta else "stage1"
    out_dir = f"runs/seed{args.seed}"; os.makedirs(out_dir, exist_ok=True)

    src = pd.read_csv(f"source_split_seed{args.seed}.csv")
    ext = pd.read_csv("external.csv")
    parts = {s: src[src["split"] == s].reset_index(drop=True) for s in ["train", "val", "cal", "test"]}

    ds_tr = LesionDS(parts["train"], train=True)
    dl_tr = DataLoader(ds_tr, batch_size=args.bs, shuffle=True, num_workers=args.workers,
                       drop_last=True, pin_memory=True)
    ds_val = LesionDS(parts["val"])

    model = Stage1(use_meta=not args.no_meta).to(dev)
    head = [p for n, p in model.named_parameters() if not n.startswith("features")]
    opt = torch.optim.AdamW([{"params": model.features.parameters(), "lr": 1e-4},
                             {"params": head, "lr": 1e-3}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss(weight=class_weights(ds_tr.y).to(dev))
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")

    best, bad, ckpt = -1, 0, f"{out_dir}/{tag}.pt"
    for ep in range(args.epochs):
        model.train(); t0 = time.time(); tot = 0
        for x, m, a, y in dl_tr:
            x, m, a, y = x.to(dev), m.to(dev), a.to(dev), y.to(dev)
            a = train_mask(a)
            with torch.autocast("cuda", enabled=dev == "cuda"):
                loss = crit(model(x, m, a)[0], y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item()
        sched.step()
        lo, _ = infer(model, ds_val, dev, workers=args.workers)
        bacc = balanced_accuracy_score(ds_val.y, lo.argmax(1))
        print(f"ep {ep:02d} loss {tot/len(dl_tr):.4f} val BAcc {bacc:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if bacc > best:
            best, bad = bacc, 0; torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= 5:
                print("early stop"); break

    model.load_state_dict(torch.load(ckpt)); model.eval()
    out = {}
    out["train_111_logits"], out["train_111_phi"] = infer(model, LesionDS(parts["train"]), dev, workers=args.workers)
    for name, df in [("val", parts["val"]), ("cal", parts["cal"]), ("test", parts["test"]), ("ext", ext)]:
        ds = LesionDS(df)
        out[f"{name}_y"] = ds.y
        for combo in MASK_COMBOS:
            lo, ph = infer(model, ds, dev, combo, workers=args.workers)
            out[f"{name}_{combo}_logits"], out[f"{name}_{combo}_phi"] = lo, ph
    np.savez_compressed(f"{out_dir}/{tag}.npz", **out)
    print("saved", f"{out_dir}/{tag}.npz")


if __name__ == "__main__":
    main()
