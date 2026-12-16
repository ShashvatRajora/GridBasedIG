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
)
from .model_manager import ModelManager


class ImageGenerationService:
    """
    Component 1: Image Generation Service.

    Responsible for:
    - validating the generation request
    - invoking the local FLUX model
    - saving the generated parent image
    - saving generation metadata
    """

    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager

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
    ) -> dict:

        # ----------------------------------------------------
        # Validate request
        # ----------------------------------------------------

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if not (256 <= width <= 512 and 256 <= height <= 512 and width % 16 == 0 and height % 16 == 0):
            raise ValueError(
                "Width and height must be multiples of 16 between 256 and 512."
            )

        if not 1 <= steps <= 8:
            raise ValueError(
                "Inference steps must be between 1 and 8."
            )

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
        print(f"Resolution: {width}x{height}")
        print(f"Steps:      {steps}")
        print(f"Seed:       {seed}")
        print()

        generation_start = time.time()

        image = self.model_manager.generate(
            prompt=prompt,
            width=width,
            height=height,
            steps=steps,
            seed=seed,
        )

        generation_time = time.time() - generation_start

        # ----------------------------------------------------
        # Save image
        # ----------------------------------------------------

        # Build metadata before publishing either output.

        metadata = {
            "job_id": job_id,
            "revision_id": revision_id,
            "type": "parent_image",
            "model": MODEL_NAME,
            "model_revision": MODEL_REVISION,
            "precision": DTYPE_NAME,
            "prompt": prompt,
            "seed": seed,
            "width": width,
            "height": height,
            "num_inference_steps": steps,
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
            "width": width,
            "height": height,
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
