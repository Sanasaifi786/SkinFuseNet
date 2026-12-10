"""Cascade inference service (Stage 1 MobileNetV3-S -> router -> Stage 2 DINOv2 ViT-S/14)."""
import base64
import importlib.util
import io
import json
import logging
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from fastapi import HTTPException
from PIL import Image
from scipy.special import softmax
from sklearn.neighbors import NearestNeighbors

logger = logging.getLogger("uvicorn.info")

CASCADE_DIR = Path(__file__).resolve().parents[3] / "cascade"
_spec = importlib.util.spec_from_file_location("cascade_common", str(CASCADE_DIR / "common.py"))
_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_common)

Stage1 = _common.Stage1
Stage2Head = _common.Stage2Head
MEAN = _common.MEAN
STD = _common.STD

_TF = T.Compose([T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])
_lock = threading.Lock()
_bundle = None


def cascade_available() -> bool:
    return (
        (CASCADE_DIR / "cascade_config.json").is_file()
        and (CASCADE_DIR / "models" / "stage1.pt").is_file()
        and (CASCADE_DIR / "models" / "stage2_vits14.pt").is_file()
    )


def load_cascade_models():
    global _bundle
    if _bundle is not None:
        return _bundle
    with _lock:
        if _bundle is not None:
            return _bundle
        if not cascade_available():
            logger.warning("Cascade artifacts not found in %s; cascade predictions unavailable.", CASCADE_DIR)
            return None

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg = json.loads((CASCADE_DIR / "cascade_config.json").read_text(encoding="utf-8"))
        costs_path = CASCADE_DIR / "costs.json"
        costs = json.loads(costs_path.read_text(encoding="utf-8")) if costs_path.is_file() else {}
        s1_gf = float(costs.get("s1", {}).get("gflops", 0.0581))
        s2_gf = float(costs.get("s2_vits", {}).get("gflops", 6.136))

        s1 = Stage1(use_meta=True, pretrained=False).to(dev)
        s1.load_state_dict(torch.load(CASCADE_DIR / "models" / "stage1.pt", map_location=dev))
        s1.eval()

        dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(dev).eval()
        s2_cfg = cfg.get("stage2_config", {})
        s2_head = Stage2Head(
            int(s2_cfg.get("feat_dim", 384)),
            use_meta=True,
            hidden=int(s2_cfg.get("hidden", 256)),
            dropout=float(s2_cfg.get("dropout", 0.3)),
            std_feat=bool(s2_cfg.get("std_feat", False)),
        ).to(dev)
        s2_head.load_state_dict(torch.load(CASCADE_DIR / "models" / "stage2_vits14.pt", map_location=dev))
        s2_head.eval()

        nn_index = None
        if cfg.get("router") == "R4" and cfg.get("knn_bank_path"):
            bank = np.load(CASCADE_DIR / cfg["knn_bank_path"])
            k = int(cfg.get("knn_k", 50))
            nn_index = NearestNeighbors(n_neighbors=k, metric="euclidean").fit(bank)

        _bundle = {
            "device": dev,
            "cfg": cfg,
            "s1": s1,
            "dino": dino,
            "s2_head": s2_head,
            "nn_index": nn_index,
            "s1_gf": s1_gf,
            "s2_gf": s2_gf,
        }
        logger.info("Loaded Cascade models (router=%s, tau=%s) on %s.", cfg["router"], cfg["tau"], dev)
        return _bundle


def _encode_single_meta(age: Optional[float], sex: Optional[str], region: Optional[str], cfg: dict):
    age_mean, age_std = cfg["age_norm"]
    regions = cfg["regions"]
    region_map = cfg["region_map"]

    a = np.zeros((1, 3), dtype=np.float32)
    m = np.zeros((1, 7), dtype=np.float32)

    if age is not None and not np.isnan(age) and age > 0:
        m[0, 0] = (float(age) - age_mean) / age_std
        a[0, 0] = 1.0

    if sex is not None and str(sex).strip():
        sx = str(sex).strip().lower()
        if sx in ("male", "m", "0"):
            m[0, 1] = 0.0
            a[0, 1] = 1.0
        elif sx in ("female", "f", "1"):
            m[0, 1] = 1.0
            a[0, 1] = 1.0

    if region is not None and str(region).strip():
        r_clean = str(region).strip().lower()
        rk = region_map.get(r_clean) or {"trunk": "torso", "acral": "other"}.get(r_clean)
        if rk in regions:
            m[0, 2 + regions.index(rk)] = 1.0
            a[0, 2] = 1.0

    return torch.from_numpy(m), torch.from_numpy(a)


def _router_score(cfg: dict, bundle: dict, p1: np.ndarray, phi: np.ndarray, a_np: np.ndarray) -> float:
    router = cfg["router"]
    r1 = float(1.0 - p1.max())
    p_clip = np.clip(p1, 1e-12, 1.0)
    r2 = float(-np.sum(p_clip * np.log(p_clip)))

    if router == "R1":
        return r1
    if router == "R2":
        return r2
    if router == "R3":
        q_hat = float(cfg["q_hat"])
        csum = np.cumsum(-np.sort(-p1))
        set_size = int(np.argmax(csum >= q_hat) + 1)
        return float(set_size + 1e-3 * r1)
    if router == "R4":
        phi_n = phi / max(float(np.linalg.norm(phi)), 1e-12)
        d, _ = bundle["nn_index"].kneighbors(phi_n.reshape(1, -1))
        return float(d.mean())
    if router == "R6":
        abar = float(a_np.mean())
        x = np.array([r1, r2, abar, r1 * abar, r2 * abar], dtype=np.float64)
        logit = float(np.dot(cfg["r6_coef"], x) + cfg["r6_intercept"])
        return float(1.0 / (1.0 + np.exp(-logit)))
    raise ValueError(f"Unsupported router in cascade_config.json: {router}")


def _stage1_gradcam_b64(s1, x: torch.Tensor, m: torch.Tensor, a: torch.Tensor, target_cls: int, pil_256: Image.Image) -> str:
    acts = []
    hook = s1.features[-1].register_forward_hook(lambda _mod, _inp, out: acts.append(out))
    s1.zero_grad(set_to_none=True)
    logits, _ = s1(x, m, a)
    act = acts[0]
    act.retain_grad()
    logits[0, target_cls].backward()
    hook.remove()

    w = act.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * act).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
    mx = cam.max()
    if mx > 1e-8:
        cam = cam / mx

    crop_224 = T.CenterCrop(224)(pil_256)
    base_rgb = np.array(crop_224)
    heat_bgr = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(0.6 * base_rgb + 0.4 * heat_rgb)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else None


def run_cascade_inference(
    image_bytes: bytes,
    age: Optional[float] = None,
    sex: Optional[str] = None,
    region: Optional[str] = None,
) -> dict:
    bundle = load_cascade_models()
    if bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Cascade model artifacts are unavailable. Run cascade/export_cascade.py first.",
        )

    cfg = bundle["cfg"]
    dev = bundle["device"]
    pil_256 = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((256, 256), Image.BILINEAR)
    x = _TF(pil_256).unsqueeze(0).to(dev)
    m_cpu, a_cpu = _encode_single_meta(age, sex, region, cfg)
    m, a = m_cpu.to(dev), a_cpu.to(dev)

    with torch.no_grad():
        z1, phi = bundle["s1"](x, m, a)
        p1 = softmax(z1[0].cpu().numpy() / float(cfg["temperature"]))
        score = _router_score(cfg, bundle, p1, phi[0].cpu().numpy(), a_cpu.numpy())
        tau = float(cfg["tau"])
        escalated = bool(score > tau)

        if escalated:
            feat_mode = cfg.get("stage2_config", {}).get("feat_mode", "cls")
            if feat_mode == "last4_patch":
                inter = bundle["dino"].get_intermediate_layers(x, n=4, return_class_token=True, norm=True)
                cls_feat = torch.cat([cls for _, cls in inter] + [inter[-1][0].mean(1)], dim=1)
            elif feat_mode == "last4":
                inter = bundle["dino"].get_intermediate_layers(x, n=4, return_class_token=True, norm=True)
                cls_feat = torch.cat([cls for _, cls in inter], dim=1)
            else:
                cls_feat = bundle["dino"](x)
            z2 = bundle["s2_head"](cls_feat, m, a)
            probs_arr = softmax(z2[0].cpu().numpy())
            stage_used = 2
            est_gflops = round(bundle["s1_gf"] + bundle["s2_gf"], 4)
        else:
            probs_arr = p1
            stage_used = 1
            est_gflops = round(bundle["s1_gf"], 4)

    classes = cfg["classes"]
    pred_idx = int(np.argmax(probs_arr))
    label = classes[pred_idx]
    probs = {c: round(float(p), 4) for c, p in zip(classes, probs_arr)}

    # Keep sum within [0.98, 1.02] and exact UI compatibility
    s1_pred_idx = int(np.argmax(p1))
    gradcam_b64 = _stage1_gradcam_b64(bundle["s1"], x, m, a, s1_pred_idx, pil_256)

    return {
        "model": "cascade",
        "label": label,
        "probs": probs,
        "stage_used": stage_used,
        "escalated": escalated,
        "router_score": round(score, 6),
        "threshold": round(tau, 6),
        "est_gflops": est_gflops,
        "predicted_class": label,
        "confidence": round(float(probs_arr[pred_idx]), 4),
        "probabilities": probs,
        "gradcam_image": gradcam_b64,
    }
