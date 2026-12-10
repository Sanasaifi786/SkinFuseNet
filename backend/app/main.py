import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import predict
from app.services.cascade_inference import load_cascade_models
from app.services.inference import get_model


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_model()
    load_cascade_models()
    yield


app = FastAPI(
    title="SkinFuseNet API",
    version="0.4.0",
    description="Multimodal skin lesion classification with SkinFuseNet v3 and Cost-Aware Cascade.",
    lifespan=lifespan,
)

cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept", "Authorization"],
)

app.include_router(predict.router)
