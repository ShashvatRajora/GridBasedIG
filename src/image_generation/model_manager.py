r"""
Loads FLUX.2, applies sequential CPU offloading for the 8 GB GPU, runs inference with a seeded generator, and unloads the model when requested.
"""

#model_manager.py
import gc
from typing import Optional

# IMPORTANT:
# config must load environment variables before torch/diffusers are imported.
from .config import MODEL_NAME, MODEL_REVISION, LOCAL_MODEL_PATH, LOCAL_MODEL_SOURCE, TORCH_DTYPE, LOCAL_OFFLOAD_MODE

import torch
from diffusers import DiffusionPipeline


class ModelManager:
    def __init__(self):
        self.pipe: Optional[DiffusionPipeline] = None
        self.loaded = False

    def load(self) -> None:
        if self.loaded:
            print("Model is already loaded.")
            return

        print("=" * 60)
        print("Loading configured local image model")
        print("=" * 60)
        print(f"Model: {MODEL_NAME}")
        print(f"Source: {LOCAL_MODEL_SOURCE}")
        print(f"Data type: {TORCH_DTYPE}")
        print()

        # Same loading configuration as the known-working test_flux.py
        load_options = {"dtype": TORCH_DTYPE}
        if MODEL_REVISION and not LOCAL_MODEL_PATH:
            load_options["revision"] = MODEL_REVISION
        self.pipe = DiffusionPipeline.from_pretrained(LOCAL_MODEL_SOURCE, **load_options)

        # Required for the 8 GB RTX 4060.
        # These are applied immediately after loading, exactly as in test_flux.py.
        if LOCAL_OFFLOAD_MODE == "sequential":
            self.pipe.enable_sequential_cpu_offload()
        else:
            self.pipe.enable_model_cpu_offload()
        if hasattr(self.pipe, "enable_attention_slicing"):
            self.pipe.enable_attention_slicing()

        self.loaded = True

        print("Model loaded successfully.")
        print()

    def generate(
        self,
        prompt: str,
        width: int,
        height: int,
        steps: int,
        seed: int,
    ):
        if not self.loaded or self.pipe is None:
            raise RuntimeError(
                "Model is not loaded. Call load() before generate()."
            )

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        print("Generating image...")
        print(f"Prompt: {prompt}")
        print(f"Resolution: {width}x{height}")
        print(f"Steps: {steps}")
        print(f"Seed: {seed}")

        generator = torch.Generator(
            device="cpu"
        ).manual_seed(seed)

        with torch.inference_mode():
            result = self.pipe(
                prompt=prompt,
                height=height,
                width=width,
                num_inference_steps=steps,
                generator=generator,
            )

        if result is None:
            raise RuntimeError("Pipeline returned None.")

        if not hasattr(result, "images"):
            raise RuntimeError(
                "Pipeline result does not contain 'images'."
            )

        if len(result.images) == 0:
            raise RuntimeError(
                "Pipeline returned zero images."
            )

        image = result.images[0]

        del result

        print(
            f"Generation completed. "
            f"Image size: {image.size}"
        )

        return image

    def unload(self) -> None:
        if self.pipe is not None:
            del self.pipe

        self.pipe = None
        self.loaded = False

        gc.collect()

        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            except RuntimeError:
                pass

        print(
            "Model unloaded and GPU memory released."
        )
