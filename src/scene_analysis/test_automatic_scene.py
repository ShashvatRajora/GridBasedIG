from pathlib import Path

from PIL import Image

from src.scene_analysis.automatic_scene import (
    AutomaticSceneAnalyzer,
)


PROJECT_DIR = (
    Path(__file__).resolve().parents[2]
)

IMAGE_PATH = (
    PROJECT_DIR
    / "storage"
    / "parent_20261003T190255Z.png"
)


print("=" * 70)
print("FULL AUTOMATIC SCENE ANALYSIS TEST")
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


analyzer = AutomaticSceneAnalyzer()

try:

    scene = analyzer.analyze(
        image
    )

finally:

    image.close()


print()
print("=" * 70)
print("FULL SCENE ANALYSIS COMPLETE")
print("=" * 70)

print(
    f"Scene ID: "
    f"{scene.get('scene_id')}"
)

print(
    f"Objects: "
    f"{len(scene.get('objects', []))}"
)

print(
    f"Stuff: "
    f"{len(scene.get('stuff', []))}"
)

print(
    f"Raw proposals: "
    f"{scene.get('analysis', {}).get('raw_sam_proposals', 0)}"
)

print(
    f"Filtered proposals: "
    f"{scene.get('analysis', {}).get('filtered_sam_proposals', 0)}"
)

print(
    f"Unlabeled regions: "
    f"{len(scene.get('unlabeled_regions', []))}"
)

scene_directory = (
    scene.get("paths", {})
    .get("scene_directory")
)

scene_file = (
    Path(scene_directory)
    / "automatic_scene.json"
)

print(
    f"Output: {scene_file}"
)

print()
print("Objects:")

for obj in scene.get(
    "objects",
    [],
):

    print(
        f"  {obj['object_id']} | "
        f"{obj['semantic_label']} | "
        f"pixels={obj['mask_pixels']} | "
        f"mask={obj['mask_file']}"
    )

print()
print("Unlabeled regions:")

for region in scene.get(
    "unlabeled_regions",
    [],
):

    print(
        f"  {region['region_id']} | "
        f"bbox={region['bbox']} | "
        f"requires_user_selection="
        f"{region['requires_user_selection']}"
    )