import hmac
import secrets
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, model_validator

from src.image_generation.config import (
    LOCAL_MODEL_ENABLED, LOCAL_MAX_HEIGHT, LOCAL_MAX_STEPS, LOCAL_MAX_WIDTH, MODEL_NAME, LOCAL_MODEL_SOURCE,
)

from .generation_jobs import GenerationJobs


class ImageGenerationRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    provider: Literal["local", "openrouter"] = "local"
    model: str | None = Field(default=None, min_length=3, max_length=200, pattern=r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
    width: int = Field(default=512, ge=256, le=2048, multiple_of=16)
    height: int = Field(default=512, ge=256, le=2048, multiple_of=16)
    steps: int = Field(default=4, ge=1, le=100)
    seed: int = Field(default=42, ge=0, le=4294967295)

    @model_validator(mode="after")
    def check_provider_settings(self):
        if self.provider == "local":
            if not LOCAL_MODEL_ENABLED:
                raise ValueError("Local model is disabled; configure a hosted provider")
            if self.model is not None and self.model not in {MODEL_NAME, LOCAL_MODEL_SOURCE}:
                raise ValueError("Local model must match the configured model source")
            if self.width > LOCAL_MAX_WIDTH or self.height > LOCAL_MAX_HEIGHT or self.steps > LOCAL_MAX_STEPS:
                raise ValueError("Local request exceeds the configured width, height or step maximum")
        else:
            if not self.model:
                raise ValueError("Select an OpenRouter image model ID")
            if self.model_fields_set & {"width", "height", "steps", "seed"}:
                raise ValueError("OpenRouter model controls vary; omit width, height, steps and seed")
        return self


def create_router(jobs: GenerationJobs) -> APIRouter:
    key_file = jobs.service.storage_dir / ".module1_api_key"
    if not key_file.exists():
        try:
            with key_file.open("x", encoding="utf-8") as file:
                file.write(secrets.token_urlsafe(32))
        except FileExistsError:
            pass
    api_key = key_file.read_text(encoding="utf-8").strip()
    if not api_key:
        raise RuntimeError("Module 1 API key file is empty")
    bearer = HTTPBearer(auto_error=False)

    def require_key(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
        if credentials is None or not hmac.compare_digest(credentials.credentials, api_key):
            raise HTTPException(status_code=401, detail="Invalid or missing Module 1 API key")

    router = APIRouter(prefix="/api/v1/images", dependencies=[Depends(require_key)])

    def describe_job(job: dict) -> dict:
        job_id = job["job_id"]
        job["status_url"] = f"/api/v1/images/jobs/{job_id}"
        if job["status"] == "succeeded":
            seconds = job["result"].get("generation_time_seconds") if job["result"] else None
            duration = f" in {seconds:.2f} seconds" if isinstance(seconds, (int, float)) else ""
            image_path, error = jobs.image_for_job(job)
            job["message"] = (f"Image generation completed{duration}. The image is ready to view or delete."
                              if image_path else f"Image generation completed{duration}, but {error.lower()}.")
            job["image_available"] = image_path is not None
            job["image_url"] = f"/api/v1/images/jobs/{job_id}/image" if image_path else None
        elif job["status"] == "failed":
            job["message"] = "Image generation failed. Check the error field."
        elif job["status"] == "running":
            job["message"] = "Image generation is running. Check this job status again."
        else:
            job["message"] = "Image generation is queued. Check this job status for completion."
        return job

    @router.post(
        "/generate", status_code=202, tags=["Image Generation"],
        summary="Create an image generation job",
        description=("Choose provider=local (default) for the configured Diffusers model, or "
                     "provider=openrouter with an image model ID and OPENROUTER_API_KEY in .env. "
                     "For OpenRouter, omit width, height, steps and seed because support varies by model. "
                     "The key and image model are checked without generating before the job is queued. "
                     "Submit a prompt and settings. Returns HTTP 202 and a job ID immediately; "
                     "the image is generated in the background. Use GET /api/v1/images/jobs/{job_id} "
                     "to check for completion, then retrieve the image."),
    )
    def generate_image(request: ImageGenerationRequest):
        if not request.prompt.strip():
            raise HTTPException(status_code=422, detail="Prompt cannot be blank")
        try:
            data = request.model_dump(exclude_none=True)
            if request.provider == "openrouter":
                jobs.service.hosted_backend.validate_model(request.model)
                for field in ("width", "height", "steps", "seed"):
                    data.pop(field, None)
            return describe_job(jobs.submit(data))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @router.get(
        "/providers", tags=["Image Generation"], summary="Show configured generation choices",
        description="Report the local model and whether the OpenRouter key is configured. Does not reveal the key.",
    )
    def list_providers():
        return {"local": {"enabled": LOCAL_MODEL_ENABLED, "model": MODEL_NAME if LOCAL_MODEL_ENABLED else None,
                          "source": LOCAL_MODEL_SOURCE if LOCAL_MODEL_ENABLED else None,
                          "loaded": jobs.service.model_manager.loaded},
                "openrouter": {"configured": jobs.service.hosted_backend.configured}}

    @router.get(
        "/providers/openrouter/check", tags=["Image Generation"],
        summary="Validate OpenRouter key and image model",
        description=("Check the configured key with OpenRouter and verify that the selected model ID "
                     "appears in its image catalog. This check does not generate or bill for an image."),
    )
    def check_openrouter_model(model: str = Query(min_length=3, max_length=200)):
        try:
            return jobs.service.hosted_backend.validate_model(model)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @router.get(
        "/jobs", tags=["DB Traversal"], summary="List saved generation jobs",
        description=("List saved jobs newest first, including their status and whether each image "
                     "is available. Use limit and offset to browse; copy a job ID to inspect it."),
    )
    def list_generation_jobs(
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
    ):
        return jobs.list_jobs(limit=limit, offset=offset)

    @router.get(
        "/jobs/{job_id}", tags=["DB Traversal"], summary="Check one generation job",
        description=("Enter a job ID to see its original request, progress, result or error, "
                     "and completion message. Poll this endpoint until the status is succeeded or failed."),
    )
    def get_generation_job(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return describe_job(job)

    @router.get(
        "/jobs/{job_id}/image", tags=["DB Traversal"], summary="View the image for one job",
        description=("Return this job's PNG only when its image and metadata exist and the "
                     "metadata matches the job ID. Returns 404 if the image is unavailable."),
    )
    def get_generated_image(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        image_path, error = jobs.image_for_job(job)
        if image_path is None:
            raise HTTPException(status_code=404, detail=error)
        return FileResponse(image_path, media_type="image/png")

    
    @router.delete(
        "/jobs/{job_id}", status_code=204, tags=["DB Traversal"],
        summary="Delete a job and its saved files",
        description=("Delete this job's SQLite row, generated PNG, and metadata JSON. "
                     "Returns 204 on success, 404 if the job is absent, or 409 while it is running."),
    )
    def delete_generation_job(job_id: str):
        try:
            deleted = jobs.delete(job_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="Job not found")

    return router
