r"""
Loads .env, directs the Hugging Face cache to D:, reads the model, image size, steps, seed, and precision, and checks for CUDA.
"""


import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parents[2]

# Project settings take precedence over inherited variables from other projects.
load_dotenv(PROJECT_DIR / ".env", override=True)


# Environment configuration
HF_HOME = os.getenv("HF_HOME")

if not HF_HOME:
    raise RuntimeError(
        "HF_HOME is not set in .env"
    )

MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "black-forest-labs/FLUX.2-klein-4B"
)
MODEL_REVISION = os.getenv("MODEL_REVISION") or None

MODEL_DIR = os.getenv(
    "MODEL_DIR",
    str(PROJECT_DIR / "models")
)

STORAGE_DIR = os.getenv(
    "STORAGE_DIR",
    str(PROJECT_DIR / "storage")
)


# ============================================================
# Hugging Face cache configuration
#
# IMPORTANT:
# These variables must be configured BEFORE importing
# torch, diffusers, transformers, or huggingface_hub.
# ============================================================

os.environ["HF_HOME"] = HF_HOME

os.environ["HF_HUB_CACHE"] = os.path.join(
    HF_HOME,
    "hub"
)

os.environ["HF_ASSETS_CACHE"] = os.path.join(
    HF_HOME,
    "assets"
)

os.environ["TRANSFORMERS_CACHE"] = os.path.join(
    HF_HOME,
    "transformers"
)

# Windows may not support Hugging Face's default symlink behaviour. Disabling the warning does not change wherethe cache is stored.
os.environ.setdefault(
    "HF_HUB_DISABLE_SYMLINKS_WARNING",
    "1"
)

# CUDA memory configuration
os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "expandable_segments:True"
)
import torch


# Image generation configuration
IMAGE_WIDTH = int(
    os.getenv("IMAGE_WIDTH", "512")
)

IMAGE_HEIGHT = int(
    os.getenv("IMAGE_HEIGHT", "512")
)

INFERENCE_STEPS = int(
    os.getenv("INFERENCE_STEPS", "4")
)

SEED = int(
    os.getenv("SEED", "42")
)



# PyTorch data type
DTYPE_NAME = os.getenv(
    "TORCH_DTYPE",
    "float16"
).lower()

DTYPE_BY_NAME = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

if DTYPE_NAME not in DTYPE_BY_NAME:
    raise RuntimeError(
        "TORCH_DTYPE must be either "
        "'float16' or 'bfloat16'."
    )

TORCH_DTYPE = DTYPE_BY_NAME[DTYPE_NAME]


# Hardware validation
if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is not available. "
        "GridBasedIG Component 1 requires CUDA."
    )

# Configuration display
def print_config() -> None:
    """Print the current Component 1 configuration."""

    print("=" * 60)
    print("GridBasedIG - Component 1 Configuration")
    print("=" * 60)

    print(f"Project:     {PROJECT_DIR}")
    print(f"Model:       {MODEL_NAME}")

    print(
        f"HF home:     "
        f"{os.environ['HF_HOME']}"
    )

    print(
        f"HF cache:    "
        f"{os.environ['HF_HUB_CACHE']}"
    )

    print(f"Storage:     {STORAGE_DIR}")
    print(f"Model dir:   {MODEL_DIR}")

    print(
        f"Resolution:  "
        f"{IMAGE_WIDTH}x{IMAGE_HEIGHT}"
    )

    print(f"Steps:       {INFERENCE_STEPS}")
    print(f"Seed:        {SEED}")
    print(f"Data type:   {DTYPE_NAME}")

    print(f"PyTorch:     {torch.__version__}")
    print(f"CUDA:        {torch.version.cuda}")

    print(
        f"GPU:         "
        f"{torch.cuda.get_device_name(0)}"
    )

    print("=" * 60)
