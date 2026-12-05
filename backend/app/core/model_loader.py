import os
import sys
import torch
import logging
import zipfile
from pathlib import Path

logger = logging.getLogger("uvicorn.info")
MODEL_VERSION = "v3"
ML_SOURCE_DIR = str(Path(__file__).resolve().parents[3] / "ml")

if ML_SOURCE_DIR not in sys.path:
    sys.path.insert(0, ML_SOURCE_DIR)

# Possible paths where the trained model weights might reside
CHECKPOINT_PATHS = [
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../ml/models/skinfusenet_v3.pt")),
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../ml/models/best_model_v3.pth")),
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/skinfusenet_v3.pt")),
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/best_model.pt")),
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/best_model_v3.pth")),
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../ml/models/best_model.pth")),
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../ml/models/skin_fuse_net.pt")),
    os.path.abspath("best_model.pth"),
    os.path.abspath("model.pt"),
]

def get_device() -> torch.device:
    """Returns CUDA if GPU available, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_checkpoint_path(weights_path: str = None):
    """Return the first existing local checkpoint path, without loading it."""
    candidate_paths = [weights_path] if weights_path else CHECKPOINT_PATHS
    for path in candidate_paths:
        if path and os.path.isfile(path):
            return os.path.abspath(path)
    return None


def _load_state_dict_model(checkpoint_path: str, device: torch.device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
        mmap=zipfile.is_zipfile(checkpoint_path),
    )
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint at {checkpoint_path} must contain a state dictionary.")

    state_dict = next(
        (
            checkpoint[key]
            for key in ("model_state", "model_state_dict", "state_dict")
            if key in checkpoint
        ),
        None,
    )
    if state_dict is None and checkpoint and all(
        torch.is_tensor(value) for value in checkpoint.values()
    ):
        state_dict = checkpoint
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError(f"No model state dictionary found in checkpoint: {checkpoint_path}")

    from src.model import SkinFuseNetModel

    cfg = checkpoint.get("config") if isinstance(checkpoint.get("config"), dict) else {}
    dropout = float(cfg.get("dropout", 0.3))
    num_classes = int(cfg.get("num_classes", 7))
    embed_dim = int(cfg.get("embed_dim", 512))

    model = SkinFuseNetModel(
        num_classes=num_classes,
        embed_dim=embed_dim,
        pretrained=False,
        freeze_bert=True,
        dropout=dropout,
    )
    model.load_state_dict(state_dict)
    del checkpoint, state_dict
    model.to(device)
    model.eval()
    return model


def load_trained_model(weights_path: str = None):
    """
    Loads a TorchScript model or a safe PyTorch state-dictionary checkpoint.
    The private v3 artifact is intentionally ignored by Git and must be
    present in one of the local checkpoint paths above.
    """
    device = get_device()
    candidate_paths = [weights_path] if weights_path else CHECKPOINT_PATHS

    for path in candidate_paths:
        if not path or not os.path.isfile(path):
            continue

        logger.info("Loading model from %s on %s...", path, device)
        if path.endswith(".pt"):
            try:
                model = torch.jit.load(path, map_location=device)
            except RuntimeError:
                logger.info("Checkpoint is not TorchScript; loading its state dictionary.")
            else:
                model.eval()
                logger.info("Loaded TorchScript model from %s onto %s.", path, device)
                return model

        model = _load_state_dict_model(path, device)
        logger.info("Loaded model state from %s onto %s.", path, device)
        return model

    logger.warning("No trained %s checkpoint found; predictions are unavailable.", MODEL_VERSION)
    return None
