"""stage2_exp.py -- Phase 1 Stage 2 experiments (SOURCE train/val/cal ONLY; zero test or external access)."""
import argparse
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader, Dataset
from common import CLASS_TO_ID, FEATS_DIR, K, MEAN, STD, MetaEncoder, cache_path, class_weights, encode_meta, train_mask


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


class FlexHead(nn.Module):
    def __init__(self, in_dim, hidden=256, dropout=0.3, use_meta=True):
        super().__init__()
        self.use_meta = use_meta
        if use_meta:
            self.meta = MetaEncoder(64)
        d = in_dim + (64 if use_meta else 0)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, K))

    def forward(self, f, m, a):
        if self.use_meta:
            f = torch.cat([f, self.meta(m, a)], 1)
        return self.mlp(f)


def train_one_head(F_all, m_all, a_all, y_all, idx, hidden=256, dropout=0.3, lr=1e-3, wd=1e-4,
                   ls=0.0, loss_mode="inv", std_feat=True, epochs=100, patience=10, bs=256, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    tr, va, ca = idx["train"], idx["val"], idx["cal"]

    F_tr = F_all[tr].copy()
    if std_feat:
        mu = F_tr.mean(0, keepdims=True)
        sd = np.maximum(F_tr.std(0, keepdims=True), 1e-6)
        F_use = torch.from_numpy(((F_all - mu) / sd).astype(np.float32))
    else:
        F_use = torch.from_numpy(F_all.astype(np.float32))

    ms = torch.from_numpy(m_all.copy())
    as_ = torch.from_numpy(a_all.copy())
    ys = torch.from_numpy(y_all.copy()).long()

    head = FlexHead(F_use.shape[1], hidden=hidden, dropout=dropout, use_meta=True)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    cnt = np.bincount(y_all[tr], minlength=K).astype(float)
    priors = torch.tensor(np.log(cnt / cnt.sum()), dtype=torch.float32)
    if loss_mode == "logit_adj":
        crit = nn.CrossEntropyLoss(label_smoothing=ls)
    else:
        crit = nn.CrossEntropyLoss(weight=class_weights(y_all[tr], mode=loss_mode), label_smoothing=ls)

    best, bad, state = -1.0, 0, None
    for _ in range(epochs):
        head.train()
        perm = np.random.permutation(tr)
        for i in range(0, len(perm), bs):
            b = perm[i : i + bs]
            lo = head(F_use[b], ms[b], train_mask(as_[b]))
            if loss_mode == "logit_adj":
                lo = lo + priors[None, :]
            loss = crit(lo, ys[b])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        head.eval()
        with torch.no_grad():
            v_lo = head(F_use[va], ms[va], as_[va]).numpy()
        bacc = balanced_accuracy_score(y_all[va], v_lo.argmax(1))
        if bacc > best:
            best, bad = bacc, 0
            state = {k: v.clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    head.load_state_dict(state); head.eval()
    with torch.no_grad():
        c_lo = head(F_use[ca], ms[ca], as_[ca]).numpy()
        v_lo = head(F_use[va], ms[va], as_[va]).numpy()
    t_star = fit_ts(c_lo, y_all[ca])
    v_ece = ece(softmax(v_lo / t_star, axis=1), y_all[va])
    return float(best), float(v_ece), v_lo


def run_e21():
    src = pd.read_csv("source_split_seed0.csv")
    y_all = src["label"].map(CLASS_TO_ID).values
    m_all, a_all = encode_meta(src)
    idx = {sp: np.where(src["split"] == sp)[0] for sp in ["train", "val", "cal"]}

    configs = [
        # (arch, hidden, dropout, lr, wd, ls, loss_mode, std_feat)
        ("vits14", 256, 0.3, 1e-3, 1e-4, 0.0, "inv", True),
        ("vits14", 512, 0.3, 1e-3, 1e-2, 0.0, "inv", True),
        ("vits14", 512, 0.3, 3e-4, 1e-2, 0.1, "sqrt", True),
        ("vits14", 512, 0.5, 3e-4, 1e-2, 0.1, "inv", True),
        ("vits14", 1024, 0.5, 3e-4, 1e-2, 0.1, "inv", True),
        ("vits14", 512, 0.3, 3e-3, 1e-2, 0.1, "logit_adj", True),
        ("vits14", 512, 0.3, 1e-3, 1e-2, 0.0, "logit_adj", True),
        ("vits14", 256, 0.1, 3e-4, 1e-2, 0.1, "sqrt", True),
        ("vitb14", 256, 0.3, 1e-3, 1e-4, 0.0, "inv", True),
        ("vitb14", 512, 0.3, 3e-4, 1e-2, 0.0, "inv", True),
        ("vitb14", 512, 0.5, 3e-4, 1e-2, 0.1, "inv", True),
        ("vitb14", 512, 0.3, 3e-4, 1e-2, 0.1, "sqrt", True),
        ("vitb14", 1024, 0.5, 3e-4, 1e-2, 0.1, "inv", True),
        ("vitb14", 512, 0.3, 3e-4, 1e-2, 0.0, "logit_adj", True),
        ("vitb14", 512, 0.5, 1e-3, 1e-2, 0.1, "logit_adj", True),
        ("vitb14", 256, 0.5, 3e-4, 1e-2, 0.0, "sqrt", True),
    ]

    feats_cache = {
        arch: np.load(os.path.join(FEATS_DIR, f"feats_{arch}_source.npy"))
        for arch in ["vits14", "vitb14"]
    }
    best_by_arch = {}
    for ci, (arch, hid, dr, lr, wd, ls, lmode, sf) in enumerate(configs):
        t0 = time.time()
        vb, ve, _ = train_one_head(
            feats_cache[arch], m_all, a_all, y_all, idx,
            hidden=hid, dropout=dr, lr=lr, wd=wd, ls=ls, loss_mode=lmode, std_feat=sf,
        )
        dt = time.time() - t0
        desc = f"{arch} hid={hid} dr={dr} lr={lr} wd={wd} ls={ls} loss={lmode} std={sf}"
        print(f"[E2.1-{ci:02d}] val BAcc={vb:.4f} ECE={ve:.4f} ({dt:.1f}s) | {desc}", flush=True)
        prev = best_by_arch.get(arch, (-1.0, None))
        if vb > prev[0]:
            best_by_arch[arch] = (vb, ve, desc, dt)

    print("\nBest E2.1 per arch:", {k: (round(v[0], 4), round(v[1], 4), v[2]) for k, v in best_by_arch.items()})


class ImgOnlyDS(Dataset):
    def __init__(self, df, size=224):
        self.paths = [cache_path(i) for i in df["image"]]
        if size == 224:
            self.tf = T.Compose([T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])
        else:
            rz = int(round(size * 256 / 224))
            self.tf = T.Compose([T.Resize(rz, interpolation=T.InterpolationMode.BILINEAR),
                                 T.CenterCrop(size), T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB"))


@torch.no_grad()
def extract_rich(arch, mode):
    src = pd.read_csv("source_split_seed0.csv")
    size = 336 if mode in ("res336", "res336_last4") else 224
    ds = ImgOnlyDS(src, size=size)
    bs = 32 if size == 336 else 64
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = torch.hub.load("facebookresearch/dinov2", f"dinov2_{arch}").to(dev).eval()

    feats = []
    t0 = time.time()
    n_seen = 0
    for bi, x in enumerate(DataLoader(ds, batch_size=bs, num_workers=0)):
        x = x.to(dev)
        with torch.autocast("cuda", enabled=dev == "cuda"):
            if mode == "cls_patch":
                fd = model.forward_features(x)
                vec = torch.cat([fd["x_norm_clstoken"], fd["x_norm_patchtokens"].mean(1)], dim=1)
            elif mode in ("last4", "res336_last4"):
                inter = model.get_intermediate_layers(x, n=4, return_class_token=True, norm=True)
                vec = torch.cat([cls for _, cls in inter], dim=1)
            elif mode == "res336":
                fd = model.forward_features(x)
                vec = torch.cat([fd["x_norm_clstoken"], fd["x_norm_patchtokens"].mean(1)], dim=1)
            else:
                raise ValueError(mode)
        feats.append(vec.float().cpu())
        n_seen += len(x)
        if bi == 15:
            est_min = ((time.time() - t0) / n_seen) * len(ds) / 60.0
            print(f"Estimated total extraction time: {est_min:.1f} min", flush=True)
            if mode.startswith("res336") and est_min > 30.0:
                print("ABORTED (time > 30m limit)")
                return
    out_path = os.path.join(FEATS_DIR, f"feats_{arch}_{mode}_source.npy")
    np.save(out_path, torch.cat(feats).numpy())
    print(f"Saved {out_path} in {(time.time()-t0)/60:.1f} min, shape={feats[0].shape[1]}")


def run_eval_rich(arch, mode):
    src = pd.read_csv("source_split_seed0.csv")
    y_all = src["label"].map(CLASS_TO_ID).values
    m_all, a_all = encode_meta(src)
    idx = {sp: np.where(src["split"] == sp)[0] for sp in ["train", "val", "cal"]}
    F_all = np.load(os.path.join(FEATS_DIR, f"feats_{arch}_{mode}_source.npy"))
    configs = [
        (512, 0.3, 3e-4, 1e-2, 0.0, "inv"),
        (512, 0.3, 3e-4, 1e-2, 0.1, "sqrt"),
        (512, 0.5, 3e-4, 1e-2, 0.1, "inv"),
        (512, 0.3, 1e-3, 1e-2, 0.0, "logit_adj"),
        (512, 0.3, 3e-4, 1e-2, 0.0, "logit_adj"),
        (1024, 0.5, 3e-4, 1e-2, 0.1, "sqrt"),
    ]
    best = (-1.0, None, "")
    for hid, dr, lr, wd, ls, lmode in configs:
        t0 = time.time()
        vb, ve, _ = train_one_head(
            F_all, m_all, a_all, y_all, idx,
            hidden=hid, dropout=dr, lr=lr, wd=wd, ls=ls, loss_mode=lmode, std_feat=True,
        )
        desc = f"{arch}_{mode} hid={hid} dr={dr} lr={lr} wd={wd} ls={ls} loss={lmode}"
        print(f"[{arch}_{mode}] val BAcc={vb:.4f} ECE={ve:.4f} ({time.time()-t0:.1f}s) | {desc}", flush=True)
        if vb > best[0]:
            best = (vb, ve, desc)
    print(f"Best {arch}_{mode}: val BAcc={best[0]:.4f}, ECE={best[1]:.4f} | {best[2]}")


def run_e26(arch="vits14", n_blocks=2, epochs=10, bs=32, lr_blk=1e-5, lr_head=3e-4):
    """E2.6: partial fine-tuning of last n_blocks DINOv2 blocks + head (source train/val/cal ONLY)."""
    from common import LesionDS
    torch.manual_seed(0); np.random.seed(0)
    src = pd.read_csv("source_split_seed0.csv")
    parts = {s: src[src["split"] == s].reset_index(drop=True) for s in ["train", "val", "cal"]}
    ds_tr = LesionDS(parts["train"], train=True)
    dl_tr = DataLoader(ds_tr, batch_size=bs, shuffle=True, num_workers=0, drop_last=True, pin_memory=True)
    ds_val = LesionDS(parts["val"], train=False)
    ds_cal = LesionDS(parts["cal"], train=False)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc = torch.hub.load("facebookresearch/dinov2", f"dinov2_{arch}").to(dev)
    for p in enc.parameters():
        p.requires_grad = False
    for blk in enc.blocks[-n_blocks:]:
        for p in blk.parameters():
            p.requires_grad = True
    for p in enc.norm.parameters():
        p.requires_grad = True

    in_dim = 384 if arch == "vits14" else 768
    head = FlexHead(in_dim, hidden=512, dropout=0.3, use_meta=True).to(dev)
    blk_params = [p for p in enc.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": blk_params, "lr": lr_blk}, {"params": head.parameters(), "lr": lr_head}], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    cnt = np.bincount(ds_tr.y, minlength=K).astype(float)
    priors = torch.tensor(np.log(cnt / cnt.sum()), dtype=torch.float32, device=dev)
    crit = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")

    @torch.no_grad()
    def eval_ds(ds):
        enc.eval(); head.eval(); out = []
        for x, m, a, _ in DataLoader(ds, batch_size=64, num_workers=0):
            x, m, a = x.to(dev), m.to(dev), a.to(dev)
            with torch.autocast("cuda", enabled=dev == "cuda"):
                out.append(head(enc(x), m, a).float().cpu())
        return torch.cat(out).numpy()

    best, best_state = -1.0, None
    t0 = time.time()
    for ep in range(epochs):
        enc.train(); head.train(); ep0 = time.time(); tot = 0.0
        for x, m, a, y in dl_tr:
            x, m, a, y = x.to(dev), m.to(dev), a.to(dev), y.to(dev)
            with torch.autocast("cuda", enabled=dev == "cuda"):
                lo = head(enc(x), m, train_mask(a)) + priors[None, :]
                loss = crit(lo, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(blk_params + list(head.parameters()), 1.0)
            scaler.step(opt); scaler.update()
            tot += loss.item()
        sched.step()
        v_lo = eval_ds(ds_val)
        bacc = balanced_accuracy_score(ds_val.y, v_lo.argmax(1))
        print(f"[E2.6 {arch} last{n_blocks}] ep {ep:02d} loss {tot/len(dl_tr):.4f} val BAcc={bacc:.4f} ({time.time()-ep0:.0f}s)", flush=True)
        if bacc > best:
            best = bacc
            best_state = ({k: v.cpu().clone() for k, v in enc.state_dict().items()},
                          {k: v.cpu().clone() for k, v in head.state_dict().items()})
        if (time.time() - t0) / 60.0 > 55.0:
            print("E2.6 time-box check reached")
            break
    os.makedirs("runs/seed0", exist_ok=True)
    torch.save(best_state, f"runs/seed0/e26_{arch}_last{n_blocks}.pt")
    enc.load_state_dict(best_state[0]); head.load_state_dict(best_state[1])
    t_star = fit_ts(eval_ds(ds_cal), ds_cal.y)
    v_ece = ece(softmax(eval_ds(ds_val) / t_star, axis=1), ds_val.y)
    print(f"Best E2.6 ({arch} last{n_blocks}): val BAcc={best:.4f}, val ECE={v_ece:.4f}, total={(time.time()-t0)/60:.1f}m")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("e21")
    p_ex = sub.add_parser("extract_rich")
    p_ex.add_argument("--arch", default="vits14", choices=["vits14", "vitb14"])
    p_ex.add_argument("--mode", required=True, choices=["cls_patch", "last4", "res336", "res336_last4"])
    p_ev = sub.add_parser("eval_rich")
    p_ev.add_argument("--arch", default="vits14", choices=["vits14", "vitb14"])
    p_ev.add_argument("--mode", required=True, choices=["cls_patch", "last4", "res336", "res336_last4"])
    p_ft = sub.add_parser("e26")
    p_ft.add_argument("--arch", default="vits14", choices=["vits14", "vitb14"])
    p_ft.add_argument("--n_blocks", type=int, default=2)
    p_ft.add_argument("--epochs", type=int, default=10)
    args = ap.parse_args()
    if args.cmd == "e21":
        run_e21()
    elif args.cmd == "extract_rich":
        extract_rich(args.arch, args.mode)
    elif args.cmd == "eval_rich":
        run_eval_rich(args.arch, args.mode)
    else:
        run_e26(args.arch, args.n_blocks, args.epochs)
