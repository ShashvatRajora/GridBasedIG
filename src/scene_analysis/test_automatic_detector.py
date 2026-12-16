from pathlib import Path
import json

from PIL import Image

from src.scene_analysis.automatic_detector import (
    AutomaticObjectDetector,
)


PROJECT_DIR = (
    Path(__file__).resolve().parents[2]
)

IMAGE_PATH = (
    PROJECT_DIR
    / "storage"
    / "parent_20261003T190255Z.png"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "storage"
    / "scene_analysis"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "automatic_scene.json"
)


print("=" * 70)
print("AUTOMATIC SEMANTIC SCENE ANALYSIS")
print("=" * 70)

print(
    f"Image: {IMAGE_PATH}"
)

if not IMAGE_PATH.exists():

    raise FileNotFoundError(
        f"Image not found: {IMAGE_PATH}"
    )


image = Image.open(
    IMAGE_PATH
).convert("RGB")


print(
    f"Image size: {image.size}"
)


detector = AutomaticObjectDetector()

scene = detector.detect(
    image
)


output = {

    "source_image": IMAGE_PATH.name,

    "image_size": {
        "width": image.width,
        "height": image.height,
    },

    "scene": scene,
}


with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        output,
        f,
        indent=2,
    )


print()
print("=" * 70)
print("AUTOMATIC SCENE ANALYSIS COMPLETE")
print("=" * 70)

print(
    f"Objects: "
    f"{len(scene['objects'])}"
)

print(
    f"Stuff: "
    f"{len(scene['stuff'])}"
)

print(
    f"Saved: "
    f"{OUTPUT_FILE}"
)