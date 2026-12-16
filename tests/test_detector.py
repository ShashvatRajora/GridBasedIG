import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.scene_analysis.detector import ObjectDetector


IMAGE_PATH = (
    PROJECT_ROOT / "storage" / "parent_20261003T190255Z.png"
)


LABELS = [
    "person",

    # Food / objects
    "apple",
    "cup",
    "basket",

    # Picnic setup
    "table",
    "picnic table",
    "picnic cloth",
    "tablecloth",
    "blanket",

    # Background vegetation
    "tree",
    "trees",
    "background tree",
    "tree in background",
    "group of trees",

    # Other possible objects
    "chair",
    "car",
    "dog",
    "cat",
]


def main():

    image = Image.open(IMAGE_PATH).convert("RGB")

    detector = ObjectDetector()

    try:
        detector.load()

        detections = detector.detect(
            image=image,
            labels=LABELS,
        )

        print()
        print("=" * 60)
        print("DETECTIONS")
        print("=" * 60)

        for index, detection in enumerate(
            detections,
            start=1,
        ):
            print(
                f"{index}. "
                f"{detection['label']} | "
                f"confidence={detection['confidence']} | "
                f"bbox={detection['bbox']}"
            )

        print()
        print(
            f"Total detections: {len(detections)}"
        )

    finally:
        detector.unload()


if __name__ == "__main__":
    main()