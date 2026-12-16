from pathlib import Path
import json

from PIL import Image

from src.scene_analysis.click_fallback import (
    ClickFallback,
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


image = Image.open(
    IMAGE_PATH
).convert("RGB")


fallback = ClickFallback()

# Test point.
#
# Change these coordinates to click on an
# object that RAM++ failed to discover.
#
# The top-right tree region is a useful test.
x = 430
y = 80

result = fallback.select(
    image=image,
    x=x,
    y=y,
    object_id="user-selected-01",
)


output_file = (
    OUTPUT_DIR
    / "click_selection.json"
)

with open(
    output_file,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        result,
        f,
        indent=2,
    )


print()
print("=" * 70)
print("CLICK FALLBACK COMPLETE")
print("=" * 70)

print(
    json.dumps(
        result,
        indent=2,
    )
)

print(
    f"\nSaved: {output_file}"
)