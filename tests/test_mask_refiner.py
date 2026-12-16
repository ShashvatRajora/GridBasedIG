from pathlib import Path

import numpy as np
from PIL import Image

from src.scene_analysis.detector import ObjectDetector
from src.scene_analysis.segmenter import ObjectSegmenter
from src.scene_analysis.mask_refiner import MaskRefiner


IMAGE_PATH = Path(
    Path(__file__).resolve().parents[1]
    / "storage"
    / "parent_20261003T190255Z.png"
)

LABELS = [
    "person",
    "apple",
    "cup",
    "basket",
    "table",
    "chair",
    "tree",
    "car",
    "dog",
    "cat",
]


def main():

    print("=" * 60)
    print("COMPONENT 2 - MASK REFINEMENT TEST")
    print("=" * 60)

    image = Image.open(
        IMAGE_PATH
    ).convert("RGB")

    # --------------------------------------------------
    # Detection
    # --------------------------------------------------

    detector = ObjectDetector()
    detector.load()

    detections = detector.detect(
        image=image,
        labels=LABELS,
    )

    detector.unload()

    # --------------------------------------------------
    # Segmentation
    # --------------------------------------------------

    segmenter = ObjectSegmenter()
    segmenter.load()

    results = segmenter.segment(
        image=image,
        detections=detections,
    )

    segmenter.unload()

    # --------------------------------------------------
    # Refinement
    # --------------------------------------------------

    refiner = MaskRefiner(
        min_component_area=25,
        hole_area=25,
        morph_kernel_size=3,
    )

    refined_results = refiner.refine_results(
        results
    )

    # --------------------------------------------------
    # Compare masks
    # --------------------------------------------------

    print()
    print("=" * 60)
    print("MASK COMPARISON")
    print("=" * 60)

    for index, (original, refined) in enumerate(
        zip(results, refined_results)
    ):

        original_pixels = int(
            np.sum(original["mask"] > 0)
        )

        refined_pixels = int(
            np.sum(refined["mask"] > 0)
        )

        difference = abs(
            refined_pixels - original_pixels
        )

        print(
            f"{index + 1}. "
            f"{original['label']} | "
            f"original={original_pixels} | "
            f"refined={refined_pixels} | "
            f"difference={difference}"
        )

    print()
    print("Mask refinement test completed.")


if __name__ == "__main__":
    main()