# main.py
r"""
	Starts the FastAPI application, loads the model on startup, and unloads it on shutdown.
"""

from fastapi import FastAPI

from src.image_generation.model_manager import ModelManager
from src.image_generation.service import ImageGenerationService
from src.image_generation.config import STORAGE_DIR, LOCAL_MODEL_ENABLED
from src.api.generation_jobs import GenerationJobs
from src.api.routes import create_router
from pathlib import Path


app = FastAPI(
    title="GridBasedIG",
    description="Grid-Based Intelligent Image Generation",
    version="0.1.0",
    openapi_tags=[
        {"name": "Image Generation", "description": "Create a parent image from a prompt. Generation runs in the background."},
        {"name": "DB Traversal", "description": "Find jobs, check their progress, view their images, and delete completed records and files. Authorize with the local API key first."},
    ],
)


model_manager = ModelManager()
generation_service = ImageGenerationService(model_manager)
generation_jobs = GenerationJobs(generation_service, Path(STORAGE_DIR) / "generation_jobs.sqlite3")

app.include_router(
    create_router(generation_jobs)
)


@app.on_event("startup")
def startup_event():
    print("=" * 60)
    print("GridBasedIG API")
    print("Loading image generation model...")
    print("=" * 60)

    if LOCAL_MODEL_ENABLED:
        model_manager.load()
    generation_jobs.start()

    print("API startup complete.")


@app.on_event("shutdown")
def shutdown_event():
    print("Shutting down GridBasedIG API...")
    generation_jobs.stop()
    model_manager.unload()


@app.get("/")
def root():
    return {
        "name": "GridBasedIG",
        "component": "Image Generation Service",
        "status": "running",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model_manager.loaded,
    }
