import logging
import threading
import torch
import torch.nn.functional as F
from fastapi import HTTPException
from transformers import BertTokenizer
from app.services.preprocess import decode_and_letterbox, preprocess_image
from app.core.model_loader import MODEL_VERSION, load_trained_model
from src.gradcam import GradCAM, overlay_heatmap

logger = logging.getLogger("uvicorn.info")

CLASS_NAMES = ("AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC")

_model = None
_tokenizer = None
_model_lock = threading.Lock()
_tokenizer_lock = threading.Lock()


def get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                _model = load_trained_model()
    return _model


def get_metadata_tokens(age: int, sex: str, localization: str):
    global _tokenizer
    if _tokenizer is None:
        with _tokenizer_lock:
            if _tokenizer is None:
                _tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    prompt = f"Patient: {age}-year-old {sex}. Lesion location: {localization}."
    return _tokenizer(
        prompt,
        padding="max_length",
        max_length=128,
        truncation=True,
        return_tensors="pt",
    )


def run_inference(image_bytes: bytes, age: int, sex: str, localization: str) -> dict:
    model = get_model()

    if model is None:
        raise HTTPException(
            status_code=503,
            detail=f"SkinFuseNet {MODEL_VERSION} model is unavailable. Add the private checkpoint before predicting.",
        )

    device = next(model.parameters()).device
    image_tensor = preprocess_image(image_bytes).to(device)
    tokens = get_metadata_tokens(age, sex, localization)
    input_ids = tokens["input_ids"].to(device)
    attention_mask = tokens["attention_mask"].to(device)

    with torch.no_grad():
        logits = model(image_tensor, input_ids, attention_mask)
        probabilities = F.softmax(logits, dim=1)[0]
        confidence, predicted_idx = torch.max(probabilities, dim=0)
        winner = CLASS_NAMES[predicted_idx.item()]
        confidence = round(confidence.item(), 4)
        probs = {
            name: round(prob.item(), 4)
            for name, prob in zip(CLASS_NAMES, probabilities)
        }

    gradcam_image = None
    if hasattr(model, "get_gradcam_target_layer"):
        gradcam = GradCAM(model, model.get_gradcam_target_layer())
        try:
            heatmap = gradcam.generate(
                image_tensor,
                class_idx=predicted_idx.item(),
                model_args=(input_ids, attention_mask),
            )
            aligned_image = decode_and_letterbox(image_bytes)
            gradcam_image = overlay_heatmap(aligned_image, heatmap)
        finally:
            gradcam.close()
    else:
        logger.warning("Loaded model does not expose get_gradcam_target_layer(); skipping GradCAM overlay.")

    return {
        "predicted_class": winner,
        "confidence": confidence,
        "probabilities": probs,
        "gradcam_image": gradcam_image,
    }
