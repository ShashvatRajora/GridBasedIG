import os
import json
import time
import traceback
import atexit
import gc
from pathlib import Path
from datetime import datetime, timezone

# ============================================================
# Load environment FIRST
# ============================================================

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_DIR / ".env")

HF_HOME = os.getenv("HF_HOME")
MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "black-forest-labs/FLUX.2-klein-4B"
)
STORAGE_DIR = os.getenv(
    "STORAGE_DIR",
    str(PROJECT_DIR / "storage"),
)

if not HF_HOME:
    raise RuntimeError("HF_HOME is not set in .env")

# Force Hugging Face to use D: drive
os.environ["HF_HOME"] = HF_HOME
os.environ["HF_HUB_CACHE"] = os.path.join(HF_HOME, "hub")
os.environ["HF_ASSETS_CACHE"] = os.path.join(HF_HOME, "assets")
os.environ["TRANSFORMERS_CACHE"] = os.path.join(HF_HOME, "transformers")
# Reduces CUDA allocator fragmentation. Must be set before importing torch.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ============================================================
# Imports
# ============================================================

import torch
from diffusers import DiffusionPipeline


def release_gpu_memory() -> None:
    """Release model references and cached CUDA blocks without hiding cleanup errors."""
    global pipe
    if "pipe" in globals():
        del pipe
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except RuntimeError:
            # The process may already be unwinding after a CUDA failure.
            pass


# Covers normal exits and uncaught exceptions. The OS also releases all VRAM
# when Python terminates, but this cleanup returns it sooner when possible.
atexit.register(release_gpu_memory)

# ============================================================
# Configuration
# ============================================================

OUTPUT_DIR = Path(STORAGE_DIR).expanduser().resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RUN_ID = f"parent_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
OUTPUT_IMAGE = OUTPUT_DIR / f"{RUN_ID}.png"
OUTPUT_METADATA = OUTPUT_DIR / f"{RUN_ID}.json"
OUTPUT_LOG = OUTPUT_DIR / f"{RUN_ID}.error.log"

PROMPT = (
    "A realistic picnic scene in a green park, "
    "with a picnic blanket, a wooden basket, three red apples, "
    "a ceramic cup, trees in the background, natural daylight, "
    "photorealistic"
)


WIDTH = int(os.getenv("IMAGE_WIDTH", "512"))
HEIGHT = int(os.getenv("IMAGE_HEIGHT", "512"))
STEPS = int(os.getenv("INFERENCE_STEPS", "4"))
SEED = int(os.getenv("SEED", "42"))
DTYPE_NAME = os.getenv("TORCH_DTYPE", "float16").lower()
DTYPE_BY_NAME = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
if DTYPE_NAME not in DTYPE_BY_NAME:
    raise RuntimeError("TORCH_DTYPE must be either 'float16' or 'bfloat16'.")
TORCH_DTYPE = DTYPE_BY_NAME[DTYPE_NAME]

# ============================================================
# Header
# ============================================================

print("=" * 60)
print("GridBasedIG - FLUX.2 Klein 4B")
print("=" * 60)

print(f"Model:       {MODEL_NAME}")
print(f"HF cache:    {os.environ['HF_HUB_CACHE']}")
print(f"Storage:     {OUTPUT_DIR}")
print(f"Data type:   {DTYPE_NAME}")
print(f"PyTorch:     {torch.__version__}")
print(f"CUDA:        {torch.version.cuda}")

if torch.cuda.is_available():
    print(f"GPU:         {torch.cuda.get_device_name(0)}")
else:
    raise RuntimeError("CUDA is not available.")

print()

# ============================================================
# Load model
# ============================================================

print("Loading FLUX.2 Klein 4B...")

load_start = time.time()

pipe = DiffusionPipeline.from_pretrained(
    MODEL_NAME,
    dtype=TORCH_DTYPE,
)

# Important for an 8 GB RTX 4060: this has lower VRAM use than model CPU
# offloading because it transfers smaller submodules only when they are needed.
# It is slower, but it allows the complete prompt → image → save workflow.
pipe.enable_sequential_cpu_offload()
pipe.enable_attention_slicing()

load_time = time.time() - load_start

print(f"Model loaded in {load_time:.2f} seconds")
print()

# ============================================================
# Generate
# ============================================================

print("Generating image...")
print(f"Prompt: {PROMPT}")
print(f"Resolution: {WIDTH}x{HEIGHT}")
print(f"Steps: {STEPS}")
print(f"Seed: {SEED}")

generator = torch.Generator(device="cpu").manual_seed(SEED)

generation_start = time.time()

try:
    # Keeps autograd tensors out of memory during inference, which matters on 8 GB VRAM.
    with torch.inference_mode():
        result = pipe(
            prompt=PROMPT,
            height=HEIGHT,
            width=WIDTH,
            num_inference_steps=STEPS,
            generator=generator,
        )
except BaseException:
    OUTPUT_LOG.write_text(traceback.format_exc(), encoding="utf-8")
    print(f"Generation failed. Error log: {OUTPUT_LOG}")
    release_gpu_memory()
    raise

generation_time = time.time() - generation_start

print()
print(f"Generation completed in {generation_time:.2f} seconds")

# ============================================================
# Get generated image
# ============================================================

if result is None:
    raise RuntimeError("Pipeline returned None.")

if not hasattr(result, "images"):
    raise RuntimeError("Pipeline result does not contain 'images'.")

if len(result.images) == 0:
    raise RuntimeError("Pipeline returned zero images.")

image = result.images[0]

# The PIL image is now on CPU. The model and diffusion output are no longer
# required, so free their VRAM before writing files to disk.
del result
release_gpu_memory()

print(f"Generated image object: {type(image)}")
print(f"Image size: {image.size}")

# ============================================================
# SAVE IMAGE
# ============================================================

print()
print("=" * 60)
print("SAVING IMAGE")
print("=" * 60)

print(f"Output directory:")
print(OUTPUT_DIR)

print(f"Output image:")
print(OUTPUT_IMAGE)

image.save(
    OUTPUT_IMAGE,
    format="PNG"
)

# Verify file actually exists
if not OUTPUT_IMAGE.exists():
    raise RuntimeError(
        f"Image save failed. File does not exist:\n{OUTPUT_IMAGE}"
    )

file_size_mb = OUTPUT_IMAGE.stat().st_size / (1024 * 1024)

print()
print("IMAGE SAVED SUCCESSFULLY")
print(f"Path: {OUTPUT_IMAGE}")
print(f"Size: {file_size_mb:.2f} MB")

# ============================================================
# Save metadata
# ============================================================

metadata = {
    "job_id": RUN_ID,
    "revision_id": RUN_ID,
    "model": MODEL_NAME,
    "prompt": PROMPT,
    "seed": SEED,
    "width": WIDTH,
    "height": HEIGHT,
    "num_inference_steps": STEPS,
    "load_time_seconds": round(load_time, 2),
    "generation_time_seconds": round(generation_time, 2),
    "hardware": torch.cuda.get_device_name(0),
    "pytorch": torch.__version__,
    "cuda": torch.version.cuda,
    "image_file": str(OUTPUT_IMAGE),
    "created_at": datetime.now(timezone.utc).isoformat(),
}

with open(
    OUTPUT_METADATA,
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        metadata,
        f,
        indent=4
    )

print()
print(f"Metadata saved:")
print(OUTPUT_METADATA)

# ============================================================
# Final verification
# ============================================================

print()
print("=" * 60)
print("FINAL VERIFICATION")
print("=" * 60)

print(f"Image exists:    {OUTPUT_IMAGE.exists()}")
print(f"Metadata exists: {OUTPUT_METADATA.exists()}")
print()
print("Open the generated image with:")
print(f'explorer "{OUTPUT_IMAGE}"')
print("=" * 60)

# Explicit success-path cleanup; the atexit handler remains a backup.
release_gpu_memory()
