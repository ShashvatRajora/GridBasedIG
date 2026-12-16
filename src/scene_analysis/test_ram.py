from pathlib import Path
import os
import json

from dotenv import load_dotenv


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

ENV_FILE = PROJECT_DIR / ".env"
load_dotenv(ENV_FILE)

HF_HOME = os.getenv("HF_HOME")

if not HF_HOME:
    raise RuntimeError("HF_HOME is not defined in .env")

os.environ["HF_HOME"] = HF_HOME
os.environ["HF_HUB_CACHE"] = str(Path(HF_HOME) / "hub")
os.environ["HF_ASSETS_CACHE"] = str(Path(HF_HOME) / "assets")

RAM_MODEL_DIR = Path(
    os.getenv(
        "RAM_MODEL_DIR",
        str(PROJECT_DIR / "models" / "ram")
    )
)

RAM_CHECKPOINT = (
    RAM_MODEL_DIR /
    "ram_plus_swin_large_14m.pth"
)

IMAGE_PATH = (
    PROJECT_DIR /
    "storage" /
    "parent_20261003T190255Z.png"
)

OUTPUT_DIR = (
    PROJECT_DIR /
    "storage" /
    "scene_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "ram_tags.json"


# ============================================================
# VALIDATION
# ============================================================

print("=" * 70)
print("RAM++ AUTOMATIC SCENE TAGGING")
print("=" * 70)

print(f"Project       : {PROJECT_DIR}")
print(f"Image         : {IMAGE_PATH}")
print(f"Checkpoint    : {RAM_CHECKPOINT}")
print(f"Output        : {OUTPUT_FILE}")

if not IMAGE_PATH.exists():
    raise FileNotFoundError(
        f"Image not found: {IMAGE_PATH}"
    )

if not RAM_CHECKPOINT.exists():
    raise FileNotFoundError(
        f"RAM++ checkpoint not found: {RAM_CHECKPOINT}"
    )


# ============================================================
# GPU
# ============================================================

import torch

print()
print("GPU INFORMATION")
print("-" * 70)

print("PyTorch :", torch.__version__)
print("CUDA    :", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is not available."
    )

print("GPU     :", torch.cuda.get_device_name(0))


# ============================================================
# RAM++
# ============================================================

from PIL import Image
from ram.models import ram_plus
from ram import inference_ram as inference
from ram import get_transform


IMAGE_SIZE = 384

print()
print("Loading RAM++...")

device = torch.device("cuda")

transform = get_transform(
    image_size=IMAGE_SIZE
)

model = ram_plus(
    pretrained=str(RAM_CHECKPOINT),
    image_size=IMAGE_SIZE,
    vit="swin_l",
)

model.eval()
model = model.to(device)

print("RAM++ loaded.")


# ============================================================
# INFERENCE
# ============================================================

print()
print("Running inference...")

image = (
    transform(
        Image.open(IMAGE_PATH).convert("RGB")
    )
    .unsqueeze(0)
    .to(device)
)

result = inference(
    image,
    model
)

english_tags = result[0]
chinese_tags = result[1]

print()
print("Image Tags:")
print(english_tags)


# ============================================================
# PARSE TAGS
# ============================================================

tags = [
    tag.strip()
    for tag in english_tags.split("|")
    if tag.strip()
]


# Remove accidental duplicates while preserving order
tags = list(dict.fromkeys(tags))


# ============================================================
# SAVE RESULT
# ============================================================

output = {
    "source_image": IMAGE_PATH.name,
    "model": "RAM++",
    "checkpoint": RAM_CHECKPOINT.name,
    "image_size": IMAGE_SIZE,
    "tags": tags,
    "raw_english": english_tags,
    "raw_chinese": chinese_tags,
}


with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        output,
        f,
        indent=2,
        ensure_ascii=False
    )


print()
print("=" * 70)
print("RAM++ COMPLETE")
print("=" * 70)

print(f"Tags detected : {len(tags)}")
print(f"Saved to      : {OUTPUT_FILE}")

for i, tag in enumerate(tags, 1):
    print(f"{i:02d}. {tag}")    