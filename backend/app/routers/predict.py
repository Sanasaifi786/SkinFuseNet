"""API router for the real /predict and /health endpoints."""

import logging
from typing import Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.concurrency import run_in_threadpool
from app.schemas.predict import PredictionResponse, HealthResponse
from app.core.model_loader import get_checkpoint_path
from app.services.inference import run_inference
from app.services.cascade_inference import cascade_available, run_cascade_inference

logger = logging.getLogger("uvicorn.error")
router = APIRouter()

# Valid lesion localizations from HAM10000
VALID_LOCALIZATIONS = {
    'back', 'lower extremity', 'trunk', 'upper extremity',
    'abdomen', 'face', 'hand', 'foot', 'scalp',
    'neck', 'ear', 'genital', 'acral'
}

VALID_SEX = {'male', 'female'}


@router.get("/health", response_model=HealthResponse)
def health_check():
    """Returns API health status."""
    return HealthResponse(status="ok", model_loaded=(get_checkpoint_path() is not None) or cascade_available())


@router.get("/models")
def list_models():
    """Returns selectable diagnostic models for the UI switcher."""
    return [
        {
            "id": "skinfusenet",
            "name": "SkinFuseNet v3 (7-Class)",
            "description": "Multimodal ConvNeXt + ClinicalBERT fusion checkpoint on HAM10000 (requires age, sex, location).",
            "available": get_checkpoint_path() is not None,
        },
        {
            "id": "cascade",
            "name": "Cost-Aware Cascade (6-Class)",
            "description": "Stage 1 MobileNetV3-S with selective escalation to Stage 2 DINOv2 ViT-S/14; metadata optional.",
            "available": cascade_available(),
        },
    ]


@router.post("/predict", response_model=PredictionResponse)
async def predict(
    image:        UploadFile    = File(...,            description="Dermoscopic image (JPEG/PNG)"),
    model:        str           = Form("skinfusenet",  description="Model id: skinfusenet or cascade"),
    age:          Optional[str] = Form(None,           description="Patient age 1-120 (optional for cascade)"),
    sex:          Optional[str] = Form(None,           description="Patient sex: male or female (optional for cascade)"),
    localization: Optional[str] = Form(None,           description="Anatomical lesion location"),
    region:       Optional[str] = Form(None,           description="Anatomical region alias for cascade"),
):
    """
    Accepts lesion image + patient metadata and routes to the selected model.
    """
    if image.content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{image.content_type}'. Only JPEG and PNG accepted."
        )

    contents = await image.read()
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File size {len(contents)/(1024*1024):.1f}MB exceeds 10MB limit."
        )

    selected_model = (model or "skinfusenet").strip().lower()
    region_val = region if (region and region.strip()) else localization

    if selected_model == "cascade":
        age_val = None
        if age is not None and str(age).strip():
            try:
                age_val = float(age)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid age '{age}'.") from exc
            if not (1 <= age_val <= 120):
                raise HTTPException(status_code=400, detail=f"Age {age_val} is invalid. Must be between 1 and 120.")
        try:
            return await run_in_threadpool(run_cascade_inference, contents, age_val, sex, region_val)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Cascade inference failed unexpectedly")
            raise HTTPException(status_code=500, detail="Cascade inference failed due to an internal error.") from exc

    if selected_model != "skinfusenet":
        raise HTTPException(status_code=400, detail=f"Unknown model '{model}'. Choose 'skinfusenet' or 'cascade'.")

    if age is None or not str(age).strip():
        raise HTTPException(status_code=400, detail="Age is required for SkinFuseNet.")
    try:
        age_int = int(float(age))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid age '{age}'.") from exc
    if not (1 <= age_int <= 120):
        raise HTTPException(status_code=400, detail=f"Age {age_int} is invalid. Must be between 1 and 120.")

    if not sex or not sex.strip():
        raise HTTPException(status_code=400, detail="Sex is required for SkinFuseNet.")
    clean_sex = sex.strip().lower()
    if clean_sex not in VALID_SEX:
        raise HTTPException(status_code=400, detail=f"Invalid sex '{sex}'. Must be 'male' or 'female'.")

    if not region_val or not region_val.strip():
        raise HTTPException(status_code=400, detail="Localization is required for SkinFuseNet.")
    clean_localization = region_val.strip().lower()
    if clean_localization not in VALID_LOCALIZATIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid localization '{region_val}'. Must be one of: {sorted(VALID_LOCALIZATIONS)}"
        )

    try:
        result = await run_in_threadpool(run_inference, contents, age_int, clean_sex, clean_localization)
        result["model"] = "skinfusenet"
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Inference failed unexpectedly")
        raise HTTPException(status_code=500, detail="Inference failed due to an internal error.") from exc
