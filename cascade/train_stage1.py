"""train_stage1.py -- fine-tune MobileNetV3-Small (+ metadata gate) and dump outputs.

Defaults reproduce v1 exactly. Extra flags enable v2 trials (warmup, EMA, sqrt weights,
label smoothing, higher resolution, stronger augmentation, mixup, grad clipping).
"""
import argparse, copy, math, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader
from common import *


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def update_ema(ema_params, model_params, ema_bufs, model_bufs, decay):
    with torch.no_grad():
        torch._foreach_mul_(ema_params, decay)
        torch._foreach_add_(ema_params, model_params, alpha=1.0 - decay)
        for eb, b in zip(ema_bufs, model_bufs):
            eb.copy_(b)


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
    # v2 flags (defaults reproduce v1)
    ap.add_argument("--out_tag", default=None)
    ap.add_argument("--backbone_lr", type=float, default=1e-4)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--label_smoothing", type=float, default=0.0)
    ap.add_argument("--weight_mode", default="inv", choices=["inv", "sqrt", "none"])
    ap.add_argument("--ema_decay", type=float, default=0.0)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--aug", default="v1", choices=["v1", "strong"])
    ap.add_argument("--mixup", type=float, default=0.0)
    ap.add_argument("--grad_clip", type=float, default=0.0)
    args = ap.parse_args()

    set_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tag = args.out_tag or ("stage1_nometa" if args.no_meta else "stage1")
    out_dir = f"runs/seed{args.seed}"; os.makedirs(out_dir, exist_ok=True)

    src = pd.read_csv(f"source_split_seed{args.seed}.csv")
    ext = pd.read_csv("external.csv")
    parts = {s: src[src["split"] == s].reset_index(drop=True) for s in ["train", "val", "cal", "test"]}

    ds_tr = LesionDS(parts["train"], train=True, img_size=args.img_size, aug=args.aug)
    dl_tr = DataLoader(ds_tr, batch_size=args.bs, shuffle=True, num_workers=args.workers,
                       drop_last=True, pin_memory=True)
    ds_val = LesionDS(parts["val"], train=False, img_size=args.img_size)

    model = Stage1(use_meta=not args.no_meta).to(dev)
    ema_model = copy.deepcopy(model).eval() if args.ema_decay > 0 else None
    if ema_model is not None:
        ema_params = [p.data for p in ema_model.parameters()]
        model_params = [p.data for p in model.parameters()]
        ema_bufs = [b.data for b in ema_model.buffers()]
        model_bufs = [b.data for b in model.buffers()]
    head = [p for n, p in model.named_parameters() if not n.startswith("features")]
    opt = torch.optim.AdamW([{"params": model.features.parameters(), "lr": args.backbone_lr},
                             {"params": head, "lr": args.head_lr}], weight_decay=args.wd)

    def lr_lambda(ep):
        if args.warmup > 0 and ep < args.warmup:
            return float(ep + 1) / float(args.warmup)
        t = (ep - args.warmup) / max(1, args.epochs - args.warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, t)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    cw = class_weights(ds_tr.y, mode=args.weight_mode).to(dev)
    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")

    best, bad, ckpt = -1.0, 0, f"{out_dir}/{tag}.pt"
    t_start = time.time()
    for ep in range(args.epochs):
        model.train(); t0 = time.time(); tot = 0.0
        for x, m, a, y in dl_tr:
            x, m, a, y = x.to(dev), m.to(dev), a.to(dev), y.to(dev)
            a = train_mask(a)
            with torch.autocast("cuda", enabled=dev == "cuda"):
                if args.mixup > 0 and np.random.rand() < 0.5:
                    lam = float(np.random.beta(args.mixup, args.mixup))
                    perm = torch.randperm(x.size(0), device=dev)
                    xm = lam * x + (1.0 - lam) * x[perm]
                    lo = model(xm, m, a)[0]
                    loss = lam * crit(lo, y) + (1.0 - lam) * crit(lo, y[perm])
                else:
                    loss = crit(model(x, m, a)[0], y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at ep {ep}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt); scaler.update()
            if ema_model is not None:
                update_ema(ema_params, model_params, ema_bufs, model_bufs, args.ema_decay)
            tot += loss.item()
        sched.step()
        eval_m = ema_model if ema_model is not None else model
        lo, _ = infer(eval_m, ds_val, dev, workers=args.workers)
        bacc = balanced_accuracy_score(ds_val.y, lo.argmax(1))
        print(f"ep {ep:02d} loss {tot/len(dl_tr):.4f} val BAcc {bacc:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if bacc > best:
            best, bad = bacc, 0; torch.save(eval_m.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop"); break

    model.load_state_dict(torch.load(ckpt, map_location=dev)); model.eval()
    out = {}
    out["train_111_logits"], out["train_111_phi"] = infer(
        model, LesionDS(parts["train"], img_size=args.img_size), dev, workers=args.workers
    )
    for name, df in [("val", parts["val"]), ("cal", parts["cal"]), ("test", parts["test"]), ("ext", ext)]:
        ds = LesionDS(df, img_size=args.img_size)
        out[f"{name}_y"] = ds.y
        for combo in MASK_COMBOS:
            lo, ph = infer(model, ds, dev, combo, workers=args.workers)
            out[f"{name}_{combo}_logits"], out[f"{name}_{combo}_phi"] = lo, ph
    np.savez_compressed(f"{out_dir}/{tag}.npz", **out)
    print(f"saved {out_dir}/{tag}.npz (best val BAcc={best:.4f}, total={(time.time()-t_start)/60:.1f}m)")


if __name__ == "__main__":
    main()
