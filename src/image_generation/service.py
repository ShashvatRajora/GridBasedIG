r"""
Validates basic inputs, calls the model manager, creates a unique job ID, saves the PNG and JSON metadata, and returns their paths.
"""

# service.py
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from .config import (
    STORAGE_DIR,
    IMAGE_WIDTH,
    IMAGE_HEIGHT,
    INFERENCE_STEPS,
    SEED,
    MODEL_NAME,
    MODEL_REVISION,
    DTYPE_NAME,
    LOCAL_MODEL_ENABLED,
    LOCAL_MODEL_PATH,
    LOCAL_MODEL_SOURCE,
    LOCAL_MAX_WIDTH,
    LOCAL_MAX_HEIGHT,
    LOCAL_MAX_STEPS,
)
from .model_manager import ModelManager
from .backends import ImageBackend, LocalDiffusersBackend
from .openrouter_backend import OpenRouterBackend


class ImageGenerationService:
    """
    Component 1: Image Generation Service.

    Responsible for:
    - validating the generation request
    - invoking the local FLUX model
    - saving the generated parent image
    - saving generation metadata
    """

    def __init__(self, model_manager: ModelManager, hosted_backend: OpenRouterBackend | None = None):
        self.model_manager = model_manager
        self.hosted_backend = hosted_backend or OpenRouterBackend()
        self.backends: dict[str, ImageBackend] = {
            "local": LocalDiffusersBackend(model_manager),
            "openrouter": self.hosted_backend,
        }

        self.storage_dir = Path(STORAGE_DIR)
        self.storage_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    def generate(
        self,
        prompt: str,
        width: int = IMAGE_WIDTH,
        height: int = IMAGE_HEIGHT,
        steps: int = INFERENCE_STEPS,
        seed: int = SEED,
        job_id: str | None = None,
        provider: str = "local",
        model: str | None = None,
    ) -> dict:

        # ----------------------------------------------------
        # Validate request
        # ----------------------------------------------------

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if provider == "local":
            if not LOCAL_MODEL_ENABLED:
                raise ValueError("Local generation is disabled in this installation")
            if model is not None and model not in {MODEL_NAME, LOCAL_MODEL_SOURCE}:
                raise ValueError("Local model must match the configured model source")
            if not (256 <= width <= LOCAL_MAX_WIDTH and 256 <= height <= LOCAL_MAX_HEIGHT
                    and width % 16 == 0 and height % 16 == 0):
                raise ValueError("Local dimensions must be multiples of 16 within the configured bounds")
            if not 1 <= steps <= LOCAL_MAX_STEPS:
                raise ValueError("Inference steps exceed the configured local maximum")
            selected_model = LOCAL_MODEL_SOURCE
            precision = DTYPE_NAME
            revision = None if LOCAL_MODEL_PATH else MODEL_REVISION
        elif provider == "openrouter":
            if not model:
                raise ValueError("An OpenRouter image model ID is required")
            selected_model = model
            precision = None
            revision = None
        else:
            raise ValueError("Unsupported image generation provider")

        # ----------------------------------------------------
        # Create generation identifiers
        # ----------------------------------------------------

        job_id = job_id or str(uuid.uuid4())
        revision_id = job_id

        timestamp = datetime.now(timezone.utc)
        timestamp_string = timestamp.strftime(
            "%Y%m%dT%H%M%SZ"
        )

        image_filename = (
            f"parent_{timestamp_string}_{job_id[:8]}.png"
        )

        metadata_filename = (
            f"parent_{timestamp_string}_{job_id[:8]}.json"
        )

        image_path = self.storage_dir / image_filename
        metadata_path = self.storage_dir / metadata_filename

        # ----------------------------------------------------
        # Generate image
        # ----------------------------------------------------

        print("=" * 60)
        print("IMAGE GENERATION SERVICE")
        print("=" * 60)
        print(f"Job ID:     {job_id}")
        print(f"Prompt:     {prompt}")
        print(f"Provider:   {provider}")
        print(f"Model:      {selected_model}")
        if provider == "local":
            print(f"Resolution: {width}x{height}")
            print(f"Steps:      {steps}")
            print(f"Seed:       {seed}")
        print()

        generation_start = time.time()

        settings = {"width": width, "height": height, "steps": steps, "seed": seed} if provider == "local" else {}
        image = self.backends[provider].generate(prompt=prompt, model=selected_model, **settings)

        generation_time = time.time() - generation_start

        # ----------------------------------------------------
        # Save image
        # ----------------------------------------------------

        # Build metadata before publishing either output.

        metadata = {
            "job_id": job_id,
            "revision_id": revision_id,
            "type": "parent_image",
            "provider": provider,
            "model": selected_model,
            "model_revision": revision,
            "precision": precision,
            "prompt": prompt,
            "seed": seed if provider == "local" else None,
            "width": image.width,
            "height": image.height,
            "num_inference_steps": steps if provider == "local" else None,
            "generation_time_seconds": round(
                generation_time,
                2,
            ),
            "image_file": str(image_path),
            "created_at": timestamp.isoformat(),
        }

        # Write and verify temporary files. If either publication fails, remove
        # both outputs so failed jobs do not leave a misleading parent image.
        temporary_image = image_path.with_suffix(".png.tmp")
        temporary_metadata = metadata_path.with_suffix(".json.tmp")
        try:
            image.save(temporary_image, format="PNG")
            with Image.open(temporary_image) as check:
                check.verify()
            with temporary_metadata.open("w", encoding="utf-8") as file:
                json.dump(metadata, file, indent=4)
            with temporary_metadata.open("r", encoding="utf-8") as file:
                json.load(file)
            os.replace(temporary_image, image_path)
            os.replace(temporary_metadata, metadata_path)
        except Exception:
            for path in (temporary_image, temporary_metadata, image_path, metadata_path):
                path.unlink(missing_ok=True)
            raise

        # ----------------------------------------------------
        # Return structured result
        # ----------------------------------------------------

        result = {
            "job_id": job_id,
            "revision_id": revision_id,
            "image_path": str(image_path),
            "metadata_path": str(metadata_path),
            "generation_time_seconds": round(
                generation_time,
                2,
            ),
            "width": image.width,
            "height": image.height,
        }

        print()
        print("IMAGE GENERATION SUCCESSFUL")
        print(f"Image:    {image_path}")
        print(f"Metadata: {metadata_path}")
        print(
            f"Generation time: "
            f"{generation_time:.2f} seconds"
        )
        print("=" * 60)

        return result
