from pathlib import Path
from typing import Dict

import numpy as np
from PIL import Image

from .segmenter import ObjectSegmenter
from .mask_refiner import MaskRefiner


class ClickFallback:

    def __init__(self):

        self.project_dir = (
            Path(__file__).resolve().parents[2]
        )

        self.scene_dir = (
            self.project_dir
            / "storage"
            / "scene_analysis"
        )

        self.mask_dir = (
            self.scene_dir
            / "masks"
        )

        self.mask_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.segmenter = ObjectSegmenter()
        self.refiner = MaskRefiner()

    def select(
        self,
        image: Image.Image,
        x: float,
        y: float,
        object_id: str = "user-selected-01",
        label: str = "user-selected",
    ) -> Dict:

        image = image.convert("RGB")

        print("=" * 70)
        print("USER CLICK FALLBACK")
        print("=" * 70)

        print(
            f"Point: ({x}, {y})"
        )

        result = self.segmenter.segment_point(
            image=image,
            x=x,
            y=y,
            label=label,
        )

        raw_mask = np.asarray(
            result["mask"]
        ).astype(bool)

        raw_pixels = int(
            raw_mask.sum()
        )

        refined_mask = self.refiner.refine(
            raw_mask
        )

        refined_mask = np.asarray(
            refined_mask
        ).astype(bool)

        refined_pixels = int(
            refined_mask.sum()
        )

        filename = (
            f"{object_id}.png"
        )

        mask_path = (
            self.mask_dir
            / filename
        )

        Image.fromarray(
            (
                refined_mask.astype(
                    np.uint8
                )
                * 255
            )
        ).save(
            mask_path
        )

        output = {
            "object_id": object_id,
            "label": label,

            # This is important:
            # the system does NOT pretend to know
            # the semantic identity.
            "semantic_type": (
                "user_confirmed_region"
            ),

            "semantic_source": (
                "user_click"
            ),

            "confidence": None,

            "editable": True,

            "selection_point": [
                float(x),
                float(y),
            ],

            "mask_file": (
                f"masks/{filename}"
            ),

            "raw_mask_pixels": (
                raw_pixels
            ),

            "mask_pixels": (
                refined_pixels
            ),
        }

        self.segmenter.unload()

        return output