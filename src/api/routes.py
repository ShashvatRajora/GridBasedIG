import hmac
import secrets
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from .generation_jobs import GenerationJobs


class ImageGenerationRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    # 512x512 is the resolution verified on the 8 GB local GPU.
    
    # Using the multiples of 16 for width and height is a common practice in image generation models to ensure compatibility
    # with the model architecture and to optimize performance. Many deep learning models
    # This helps in maintaining the integrity of the features extracted by the model and can lead to better quality outputs.
    width: int = Field(default=512, ge=256, le=512, multiple_of=16)
    height: int = Field(default=512, ge=256, le=512, multiple_of=16)
    # This constraint helps in maintaining a balance between image quality and processing time.
    steps: int = Field(default=4, ge=1, le=8) 
    seed: int = Field(default=42, ge=0, le=4294967295)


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
        description=("Submit a prompt and settings. Returns HTTP 202 and a job ID immediately; "
                     "the image is generated in the background. Use GET /api/v1/images/jobs/{job_id} "
                     "to check for completion, then retrieve the image."),
    )
    def generate_image(request: ImageGenerationRequest):
        if not request.prompt.strip():
            raise HTTPException(status_code=422, detail="Prompt cannot be blank")
        try:
            return describe_job(jobs.submit(request.model_dump()))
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
