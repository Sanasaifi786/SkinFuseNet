"""API router for the real /predict and /health endpoints."""

import logging
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.concurrency import run_in_threadpool
from app.schemas.predict import PredictionResponse, HealthResponse
from app.core.model_loader import get_checkpoint_path
from app.services.inference import run_inference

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
    return HealthResponse(status="ok", model_loaded=get_checkpoint_path() is not None)


@router.post("/predict", response_model=PredictionResponse)
async def predict(
    image:        UploadFile = File(...,  description="Dermoscopic image (JPEG/PNG)"),
    age:          int        = Form(...,  description="Patient age 1-120"),
    sex:          str        = Form(...,  description="Patient sex: male or female"),
    localization: str        = Form(...,  description="Anatomical lesion location"),
):
    """
    Accepts dermoscopic image + patient metadata.
    Returns predicted lesion class, confidence, all 7 probabilities, GradCAM heatmap.
    """

    # ── Validation ──────────────────────────────────────────────────────────

    # Check image type
    if image.content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{image.content_type}'. Only JPEG and PNG accepted."
        )

    # Read image bytes and check size
    contents = await image.read()
    if len(contents) > 10 * 1024 * 1024:    # 10MB limit
        raise HTTPException(
            status_code=413,
            detail=f"File size {len(contents)/(1024*1024):.1f}MB exceeds 10MB limit."
        )

    # Validate age
    if not (1 <= age <= 120):
        raise HTTPException(
            status_code=400,
            detail=f"Age {age} is invalid. Must be between 1 and 120."
        )

    # Validate sex
    clean_sex = sex.strip().lower()
    if clean_sex not in VALID_SEX:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid sex '{sex}'. Must be 'male' or 'female'."
        )

    # Validate localization
    clean_localization = localization.strip().lower()
    if clean_localization not in VALID_LOCALIZATIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid localization '{localization}'. Must be one of: {sorted(VALID_LOCALIZATIONS)}"
        )

    # Run only against the private trained checkpoint; no development fallback exists.
    try:
        result = await run_in_threadpool(run_inference, contents, age, clean_sex, clean_localization)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Inference failed unexpectedly")
        raise HTTPException(status_code=500, detail="Inference failed due to an internal error.") from exc

    return result
