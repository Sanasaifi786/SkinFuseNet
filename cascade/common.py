"""common.py -- shared datasets, models and helpers for the cascade pipeline."""
import os
import itertools
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

CLASSES = ["MEL", "NEV", "BCC", "AK", "SCC", "BK"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
K = len(CLASSES)
REGIONS = ["head_neck", "torso", "upper_ext", "lower_ext", "other"]
FIELD_DIMS = [1, 1, 5]          # age, sex, region (one-hot)
META_DIM = sum(FIELD_DIMS)      # 7
AGE_MEAN, AGE_STD = 55.0, 20.0
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
DATA_ROOT = "C:/Users/samee/Downloads/cascade_data"
CACHE_DIR = f"{DATA_ROOT}/cache256"
FEATS_DIR = f"{DATA_ROOT}/feats"

# all 8 field-availability combinations (age, sex, region) used for the availability sweep
MASK_COMBOS = ["".join(map(str, c)) for c in itertools.product([0, 1], repeat=3)]


def cache_path(image):
    return os.path.join(CACHE_DIR, os.path.splitext(image)[0] + ".jpg")


def encode_meta(df):
    """-> m (N,7) float32 values (zeros where missing), a (N,3) float32 availability."""
    age = df["age"].values.astype(float)
    a_age = ~np.isnan(age)
    age_n = np.where(a_age, (age - AGE_MEAN) / AGE_STD, 0.0)
    sex = df["sex"].values.astype(float)
    a_sex = ~np.isnan(sex)
    sex_v = np.where(a_sex, sex, 0.0)
    reg = np.zeros((len(df), 5))
    a_reg = np.zeros(len(df), bool)
    for i, r in enumerate(df["region"].values):
        if isinstance(r, str) and r in REGIONS:
            reg[i, REGIONS.index(r)] = 1.0
            a_reg[i] = True
    m = np.concatenate([age_n[:, None], sex_v[:, None], reg], 1).astype(np.float32)
    a = np.stack([a_age, a_sex, a_reg], 1).astype(np.float32)
    return m, a


def expand_mask(a):
    """(B,3) field mask -> (B,7) per-feature mask."""
    rep = torch.tensor(FIELD_DIMS, device=a.device)
    return torch.repeat_interleave(a, rep, dim=1)


def train_mask(a):
    """Field-level masking, availability rate r ~ U(0,1) per sample."""
    r = torch.rand(a.shape[0], 1, device=a.device)
    keep = (torch.rand_like(a) < r).float()
    return a * keep


def combo_to_tensor(combo, n, device):
    return torch.tensor([int(c) for c in combo], dtype=torch.float32, device=device).expand(n, 3)


# ----------------------------------------------------------------------------- data
def get_tf(train, img_size=224, aug="v1"):
    if train:
        if aug == "strong":
            return T.Compose([
                T.RandomResizedCrop(img_size, scale=(0.5, 1.0)),
                T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(20),
                T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
                T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.2),
                T.ToTensor(), T.Normalize(MEAN, STD),
                T.RandomErasing(p=0.25)])
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(20),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            T.ToTensor(), T.Normalize(MEAN, STD)])
    if img_size != 224:
        resize_sz = int(round(img_size * 256 / 224))
        return T.Compose([T.Resize(resize_sz, interpolation=T.InterpolationMode.BILINEAR),
                          T.CenterCrop(img_size), T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])


class LesionDS(Dataset):
    def __init__(self, df, train=False, img_size=224, aug="v1"):
        self.paths = [cache_path(i) for i in df["image"]]
        self.y = df["label"].map(CLASS_TO_ID).values
        self.m, self.a = encode_meta(df)
        self.tf = get_tf(train, img_size=img_size, aug=aug)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = self.tf(Image.open(self.paths[i]).convert("RGB"))
        return img, torch.from_numpy(self.m[i]), torch.from_numpy(self.a[i]), int(self.y[i])


# ----------------------------------------------------------------------------- models
class MetaEncoder(nn.Module):
    """bias=False everywhere so all-zero input (nothing available) gives exactly zero output:
    absent metadata can only fail to contribute."""
    def __init__(self, out=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(META_DIM + 3, 64, bias=False), nn.ReLU(),
                                 nn.Linear(64, out, bias=False), nn.ReLU())

    def forward(self, m, a):
        return self.net(torch.cat([m * expand_mask(a), a], 1))


class Stage1(nn.Module):
    def __init__(self, use_meta=True, pretrained=True):
        super().__init__()
        w = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.mobilenet_v3_small(weights=w)
        self.features, self.pool, self.dim = net.features, nn.AdaptiveAvgPool2d(1), 576
        self.use_meta = use_meta
        if use_meta:
            self.meta = MetaEncoder(64)
            self.proj = nn.Linear(64, self.dim, bias=False)
            self.gate = nn.Linear(64, self.dim, bias=False)
        self.drop, self.fc = nn.Dropout(0.2), nn.Linear(self.dim, K)

    def forward(self, x, m, a):
        f = self.pool(self.features(x)).flatten(1)
        if self.use_meta:
            e = self.meta(m, a)
            f = f + torch.sigmoid(self.gate(e)) * self.proj(e)   # gated residual: image is the base
        return self.fc(self.drop(f)), f                           # logits, penultimate feature


class Stage2Head(nn.Module):
    def __init__(self, in_dim, use_meta=True, hidden=256, dropout=0.3, std_feat=False):
        super().__init__()
        self.use_meta = use_meta
        self.std_feat = std_feat
        if std_feat:
            self.register_buffer("feat_mu", torch.zeros(1, in_dim))
            self.register_buffer("feat_sd", torch.ones(1, in_dim))
        if use_meta:
            self.meta = MetaEncoder(64)
        d = in_dim + (64 if use_meta else 0)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, K))

    def forward(self, f, m, a):
        if self.std_feat:
            f = (f - self.feat_mu) / self.feat_sd
        if self.use_meta:
            f = torch.cat([f, self.meta(m, a)], 1)
        return self.mlp(f)


def class_weights(y, mode="inv"):
    cnt = np.bincount(y, minlength=K).astype(float)
    if mode == "sqrt":
        w = np.sqrt(cnt.sum() / np.maximum(cnt, 1))
        w = w / w.mean()
    elif mode == "none":
        w = np.ones(K, dtype=float)
    else:
        w = cnt.sum() / (K * np.maximum(cnt, 1))
    return torch.tensor(w, dtype=torch.float32)
