from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.scene_analysis.segmenter import ObjectSegmenter
from src.scene_analysis.detector import ObjectDetector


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
    print("COMPONENT 2 - MASK PERSISTENCE TEST")
    print("=" * 60)

    image = Image.open(IMAGE_PATH).convert("RGB")

    # --------------------------------------------------
    # Create scene-analysis directories
    # --------------------------------------------------

    scene_name = IMAGE_PATH.stem

    scene_dir = (
        IMAGE_PATH.parent
        / "scene_analysis"
        / scene_name
    )

    masks_dir = scene_dir / "masks"
    visualizations_dir = scene_dir / "visualizations"

    masks_dir.mkdir(parents=True, exist_ok=True)
    visualizations_dir.mkdir(parents=True, exist_ok=True)

    print(f"Scene directory: {scene_dir}")

    # --------------------------------------------------
    # Grounding DINO
    # --------------------------------------------------

    detector = ObjectDetector()
    detector.load()

    detections = detector.detect(
        image=image,
        labels=LABELS,
    )

    detector.unload()

    print(f"\nDetections: {len(detections)}")

    # --------------------------------------------------
    # SAM 2.1
    # --------------------------------------------------

    segmenter = ObjectSegmenter()
    segmenter.load()

    results = segmenter.segment(
        image=image,
        detections=detections,
    )

    segmenter.unload()

    # --------------------------------------------------
    # Save masks
    # --------------------------------------------------

    overlay = image.copy()
    overlay_rgba = Image.new(
        "RGBA",
        image.size,
        (0, 0, 0, 0),
    )

    draw = ImageDraw.Draw(overlay)

    label_counts = {}

    for index, result in enumerate(results):

        label = result["label"]
        mask = result["mask"]

        # Stable object number per label
        label_counts[label] = label_counts.get(label, 0) + 1

        object_id = f"{label}-{label_counts[label]:02d}"

        # Convert mask to binary uint8
        binary_mask = (mask > 0).astype(np.uint8) * 255

        mask_image = Image.fromarray(
            binary_mask,
            mode="L",
        )

        mask_path = masks_dir / f"{object_id}.png"

        mask_image.save(mask_path)

        print(
            f"Saved: {mask_path.name} "
            f"| pixels={int((mask > 0).sum())}"
        )

        # --------------------------------------------------
        # Overlay mask
        # --------------------------------------------------

        # Give every object a different visualization shade.
        # This is only for visualization; it is NOT stored
        # as the actual object mask.
        value = (
            50 + (index * 35) % 200,
            100 + (index * 55) % 155,
            200 - (index * 25) % 150,
            100,
        )

        mask_rgba = Image.new(
            "RGBA",
            image.size,
            value,
        )

        mask_rgba.putalpha(mask_image.point(lambda p: int(p * 0.4)))

        overlay_rgba = Image.alpha_composite(
            overlay_rgba,
            mask_rgba,
        )

        # --------------------------------------------------
        # Draw bounding box
        # --------------------------------------------------

        bbox = result["bbox"]

        x1, y1, x2, y2 = bbox

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="red",
            width=2,
        )

        draw.text(
            (x1 + 3, y1 + 3),
            object_id,
            fill="red",
        )

    # --------------------------------------------------
    # Create final visualization
    # --------------------------------------------------

    visualization = Image.alpha_composite(
        overlay.convert("RGBA"),
        overlay_rgba,
    )

    visualization = Image.alpha_composite(
        visualization,
        Image.new("RGBA", image.size),
    )

    # Draw bounding boxes/text over masks
    visualization = Image.alpha_composite(
        visualization,
        overlay_rgba,
    )

    visualization = visualization.convert("RGB")

    # Re-draw boxes and labels because the mask layer
    # should remain underneath them.
    draw = ImageDraw.Draw(visualization)

    label_counts = {}

    for result in results:

        label = result["label"]

        label_counts[label] = label_counts.get(label, 0) + 1

        object_id = f"{label}-{label_counts[label]:02d}"

        x1, y1, x2, y2 = result["bbox"]

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="red",
            width=2,
        )

        draw.text(
            (x1 + 3, y1 + 3),
            object_id,
            fill="red",
        )

    visualization_path = (
        visualizations_dir / "segmentation_overlay.png"
    )

    visualization.save(visualization_path)

    print()
    print("=" * 60)
    print("OUTPUT")
    print("=" * 60)

    print(f"Masks:         {masks_dir}")
    print(f"Visualization: {visualization_path}")
    print()
    print("Mask persistence test completed.")


if __name__ == "__main__":
    main()