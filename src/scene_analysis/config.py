import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_DIR = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_DIR / ".env")


# ============================================================
# Model configuration
# ============================================================

GROUNDING_DINO_MODEL = os.getenv(
    "GROUNDING_DINO_MODEL",
    "IDEA-Research/grounding-dino-tiny",
)

SAM2_MODEL = os.getenv(
    "SAM2_MODEL",
    "facebook/sam2.1-hiera-tiny",
)


# ============================================================
# Scene analysis configuration
# ============================================================

OBJECT_CONFIDENCE_THRESHOLD = float(
    os.getenv(
        "OBJECT_CONFIDENCE_THRESHOLD",
        "0.30",
    )
)

TEXT_CONFIDENCE_THRESHOLD = float(
    os.getenv(
        "TEXT_CONFIDENCE_THRESHOLD",
        "0.25",
    )
)

MAX_OBJECTS = int(
    os.getenv(
        "MAX_OBJECTS",
        "50",
    )
)


# ============================================================
# Storage
# ============================================================

STORAGE_DIR = Path(
    os.getenv(
        "STORAGE_DIR",
        str(PROJECT_DIR / "storage"),
    )
)

SCENE_ANALYSIS_DIR = (
    STORAGE_DIR / "scene_analysis"
)

AUTO_MASK_POINTS_PER_BATCH = int(
    os.getenv("AUTO_MASK_POINTS_PER_BATCH", "16")
)

AUTO_MASK_PRED_IOU_THRESHOLD = float(
    os.getenv("AUTO_MASK_PRED_IOU_THRESHOLD", "0.80")
)

AUTO_MASK_STABILITY_THRESHOLD = float(
    os.getenv("AUTO_MASK_STABILITY_THRESHOLD", "0.80")
)

def print_config() -> None:
    print("=" * 60)
    print("GridBasedIG - Component 2 Configuration")
    print("=" * 60)

    print(
        f"Grounding DINO: "
        f"{GROUNDING_DINO_MODEL}"
    )

    print(
        f"SAM 2:          "
        f"{SAM2_MODEL}"
    )

    print(
        f"Object threshold: "
        f"{OBJECT_CONFIDENCE_THRESHOLD}"
    )

    print(
        f"Text threshold:   "
        f"{TEXT_CONFIDENCE_THRESHOLD}"
    )

    print(
        f"Max objects:      "
        f"{MAX_OBJECTS}"
    )

    print(
        f"Storage:          "
        f"{STORAGE_DIR}"
    )

    print(
        f"Scene analysis:   "
        f"{SCENE_ANALYSIS_DIR}"
    )

    print("=" * 60)