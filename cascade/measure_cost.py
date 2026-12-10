"""measure_cost.py -- Phase 4: measure parameters, GFLOPs (fvcore MAC=1 FLOP), and CPU BS=1 latency.

Usage:
  python measure_cost.py
"""
import argparse
import json
import os
import platform
import time
import numpy as np
import torch
import torch.nn as nn
from fvcore.nn import FlopCountAnalysis
from fvcore.nn.jit_handles import get_shape
from common import META_DIM, Stage1, Stage2Head


class Stage1Wrap(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Stage1(use_meta=True, pretrained=False)
        self.register_buffer("m", torch.zeros(1, META_DIM))
        self.register_buffer("a", torch.ones(1, 3))

    def forward(self, x):
        return self.model(x, self.m, self.a)[0]


class Stage2Wrap(nn.Module):
    def __init__(self, arch, in_dim, feat_mode="cls", hidden=256, std_feat=False):
        super().__init__()
        self.encoder = torch.hub.load("facebookresearch/dinov2", f"dinov2_{arch}")
        self.feat_mode = feat_mode
        self.head = Stage2Head(in_dim, use_meta=True, hidden=hidden, std_feat=std_feat)
        self.register_buffer("m", torch.zeros(1, META_DIM))
        self.register_buffer("a", torch.ones(1, 3))

    def forward(self, x):
        if self.feat_mode == "cls":
            feat = self.encoder(x)
        elif self.feat_mode == "last4":
            inter = self.encoder.get_intermediate_layers(x, n=4, return_class_token=True, norm=True)
            feat = torch.cat([cls for _, cls in inter], dim=1)
        elif self.feat_mode == "last4_patch":
            inter = self.encoder.get_intermediate_layers(x, n=4, return_class_token=True, norm=True)
            feat = torch.cat([cls for _, cls in inter] + [inter[-1][0].mean(1)], dim=1)
        else:
            raise ValueError(self.feat_mode)
        return self.head(feat, self.m, self.a)


def get_cpu_name():
    try:
        import winreg
        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        )
        name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
        return name.strip()
    except Exception:
        return platform.processor() or platform.machine()


def sdpa_flop_jit(inputs, outputs):
    """MACs for scaled_dot_product_attention: Q@K^T + Attn@V."""
    q_shape = get_shape(inputs[0])
    k_shape = get_shape(inputs[1])
    v_shape = get_shape(inputs[2])
    b = q_shape[0]
    nh = q_shape[1] if len(q_shape) == 4 else 1
    lq, dk = q_shape[-2], q_shape[-1]
    lk, dv = k_shape[-2], v_shape[-1]
    return b * nh * lq * lk * (dk + dv)


@torch.no_grad()
def profile_model(model, x, warmup=20, runs=100):
    model.eval()
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    flops = FlopCountAnalysis(model, (x,)).set_op_handle(
        "aten::scaled_dot_product_attention", sdpa_flop_jit
    )
    gflops = flops.total() / 1e9
    unsupported = flops.unsupported_ops()
    if unsupported:
        print("  [warn] unsupported fvcore ops:", dict(unsupported))

    for _ in range(warmup):
        model(x)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - t0) * 1000.0)
    ms = float(np.median(times))
    return {
        "params_m": round(params_m, 4),
        "gflops": round(gflops, 4),
        "ms": round(ms, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--runs", type=int, default=120)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    x = torch.randn(1, 3, 224, 224)
    cpu_name = get_cpu_name()
    hw = f"{cpu_name} | threads={args.threads} | torch={torch.__version__}"
    print("Hardware:", hw)
    print("FLOP convention: fvcore (1 multiply-add = 1 FLOP)")

    res = {}
    for key, builder in [
        ("s1", lambda: Stage1Wrap()),
        ("s2_vits", lambda: Stage2Wrap("vits14", 1920, feat_mode="last4_patch", hidden=512, std_feat=True)),
        ("s2_vitb", lambda: Stage2Wrap("vitb14", 3072, feat_mode="last4", hidden=512, std_feat=True)),
    ]:
        print(f"Profiling {key}...")
        m = builder()
        res[key] = profile_model(m, x, warmup=20, runs=args.runs)
        print(f"  {key}: {res[key]}")

    res["hardware"] = hw
    res["threads"] = args.threads
    res["torch_version"] = torch.__version__
    res["flops_convention"] = "fvcore_mac_1_flop"
    with open("costs.json", "w") as f:
        json.dump(res, f, indent=2)
    print("Saved costs.json")


if __name__ == "__main__":
    main()
