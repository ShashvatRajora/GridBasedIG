import gc
from typing import Dict, List

import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

from .config import PROJECT_DIR


BLIP_MODEL = "Salesforce/blip-image-captioning-base"


class SemanticLabeler:
    """
    Generates semantic descriptions for candidate image regions.

    Input:
        Candidate masks produced by SAM automatic discovery.

    Output:
        Natural-language descriptions of each region.

    This module does NOT use a predefined object list.
    """

    def __init__(self):
        self.processor = None
        self.model = None

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.loaded = False

    def load(self):

        if self.loaded:
            return

        print(
            f"Loading semantic model: {BLIP_MODEL}"
        )

        self.processor = (
            BlipProcessor.from_pretrained(
                BLIP_MODEL
            )
        )

        self.model = (
            BlipForConditionalGeneration.from_pretrained(
                BLIP_MODEL,
                torch_dtype=(
                    torch.float16
                    if self.device == "cuda"
                    else torch.float32
                ),
            )
        )

        self.model.to(self.device)
        self.model.eval()

        self.loaded = True

        print(
            "Semantic labeling model loaded."
        )

    def _prepare_region(
        self,
        image: Image.Image,
        mask,
        bbox,
    ) -> Image.Image:

        image = image.convert("RGB")

        x1, y1, x2, y2 = [
            int(value)
            for value in bbox
        ]

        # Crop to candidate bounding box.
        crop = image.crop(
            (x1, y1, x2, y2)
        )

        # Crop corresponding mask.
        mask_image = Image.fromarray(
            (mask > 0).astype("uint8") * 255
        )

        mask_crop = mask_image.crop(
            (x1, y1, x2, y2)
        )

        # White background outside the candidate.
        background = Image.new(
            "RGB",
            crop.size,
            (255, 255, 255),
        )

        background.paste(
            crop,
            mask=mask_crop,
        )

        return background

    def describe_region(
        self,
        image: Image.Image,
        mask,
        bbox,
    ) -> str:

        region = self._prepare_region(
            image,
            mask,
            bbox,
        )

        inputs = self.processor(
            images=region,
            text="a photo of",
            return_tensors="pt",
        )

        inputs = {
            key: value.to(self.device)
            if isinstance(value, torch.Tensor)
            else value
            for key, value in inputs.items()
        }

        with torch.inference_mode():

            if self.device == "cuda":

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                ):

                    output = self.model.generate(
                        **inputs,
                        max_new_tokens=20,
                        num_beams=3,
                    )

            else:

                output = self.model.generate(
                    **inputs,
                    max_new_tokens=20,
                    num_beams=3,
                )

        description = (
            self.processor.decode(
                output[0],
                skip_special_tokens=True,
            )
        )

        return description.strip()

    def label_candidates(
        self,
        image: Image.Image,
        candidates: List[Dict],
    ) -> List[Dict]:

        if not self.loaded:
            self.load()

        results = []

        for index, candidate in enumerate(
            candidates
        ):

            print(
                f"Describing "
                f"{index + 1}/{len(candidates)}: "
                f"{candidate['candidate_id']}"
            )

            description = self.describe_region(
                image=image,
                mask=candidate["mask"],
                bbox=candidate["bbox"],
            )

            result = candidate.copy()

            result["description"] = description

            results.append(result)

            print(
                f"  -> {description}"
            )

        return results

    def unload(self):

        if self.model is not None:
            del self.model

        if self.processor is not None:
            del self.processor

        self.model = None
        self.processor = None
        self.loaded = False

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

        print(
            "Semantic labeling model unloaded "
            "and GPU memory released."
        )