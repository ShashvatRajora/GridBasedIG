import gc
from typing import List, Dict

import torch
from PIL import Image
from transformers import Sam2Processor, Sam2Model

from .config import SAM2_MODEL


class ObjectSegmenter:
    """
    Generates object segmentation masks using SAM 2.1.

    Input:
        - Parent image
        - Bounding boxes from Grounding DINO

    Output:
        - One segmentation mask per detected object
    """

    def __init__(self):
        self.processor = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.loaded = False

    def load(self):
        """Load SAM 2.1 model and processor."""

        if self.loaded:
            return

        print(f"Loading SAM 2.1: {SAM2_MODEL}")
        print(f"Device: {self.device}")

        self.processor = Sam2Processor.from_pretrained(SAM2_MODEL)

        self.model = Sam2Model.from_pretrained(
            SAM2_MODEL,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        )

        self.model.to(self.device)
        self.model.eval()

        self.loaded = True

        print("SAM 2.1 loaded successfully.")

    def segment(
        self,
        image: Image.Image,
        detections: List[Dict],
    ) -> List[Dict]:
        """
        Generate masks for detected objects.

        Each detection must contain:
            label
            confidence
            bbox = [x1, y1, x2, y2]
        """

        if not self.loaded:
            self.load()

        if not detections:
            return []

        image = image.convert("RGB")

        results = []

        for index, detection in enumerate(detections):

            label = detection["label"]
            confidence = detection["confidence"]
            bbox = detection["bbox"]

            print(
                f"Segmenting {index + 1}/{len(detections)}: "
                f"{label} | bbox={bbox}"
            )

            # SAM2 expects boxes in the form:
            # [[x1, y1, x2, y2]]
            input_boxes = [[bbox]]

            inputs = self.processor(
                images=image,
                input_boxes=input_boxes,
                return_tensors="pt",
            )

            # Move tensors to the selected device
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
                        outputs = self.model(**inputs)
                else:
                    outputs = self.model(**inputs)

            # Convert model output into image-sized masks
            masks = self.processor.post_process_masks(
                outputs.pred_masks.cpu(),
                original_sizes=inputs["original_sizes"].cpu(),
            )

            # First image, first box, first mask
            mask = masks[0][0][0]

            mask = mask.numpy()

            results.append(
                {
                    "label": label,
                    "confidence": confidence,
                    "bbox": bbox,
                    "mask": mask,
                }
            )

            del inputs
            del outputs

            if self.device == "cuda":
                torch.cuda.empty_cache()

        return results

    def segment_point(
        self,
        image: Image.Image,
        x: float,
        y: float,
        label: str = "user-selected",
    ) -> Dict:
        """
        Segment an object from a user-provided positive point.

        The point is given in original image coordinates.

        Returns:
            {
                "label": ...,
                "confidence": ...,
                "point": [x, y],
                "mask": numpy.ndarray
            }
        """

        if not self.loaded:
            self.load()

        image = image.convert("RGB")

        x = float(x)
        y = float(y)

        if x < 0 or x >= image.width:
            raise ValueError(
                f"x must be between 0 and {image.width - 1}"
            )

        if y < 0 or y >= image.height:
            raise ValueError(
                f"y must be between 0 and {image.height - 1}"
            )

        print(
            f"Segmenting user-selected point: "
            f"({x:.1f}, {y:.1f})"
        )

        # SAM 2 point prompt.
        input_points = [
            [
                [
                    [
                        x,
                        y,
                    ]
                ]
            ]
        ]

        input_labels = [
            [
                [
                    1
                ]
            ]
        ]

        inputs = self.processor(
            images=image,
            input_points=input_points,
            input_labels=input_labels,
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

                    outputs = self.model(
                        **inputs
                    )

            else:

                outputs = self.model(
                    **inputs
                )

        masks = self.processor.post_process_masks(
            outputs.pred_masks.cpu(),
            original_sizes=inputs[
                "original_sizes"
            ].cpu(),
        )

        # SAM can return multiple candidate masks.
        candidate_masks = masks[0][0]

        candidate_masks = candidate_masks.numpy()

        # Select the mask containing the user's point.
        valid_candidates = []

        px = int(round(x))
        py = int(round(y))

        for index, candidate in enumerate(
            candidate_masks
        ):

            candidate = candidate.astype(bool)

            if (
                0 <= py < candidate.shape[0]
                and 0 <= px < candidate.shape[1]
                and candidate[py, px]
            ):

                area = int(
                    candidate.sum()
                )

                valid_candidates.append(
                    (
                        area,
                        index,
                        candidate,
                    )
                )

        if not valid_candidates:

            # Fall back to the first candidate.
            selected = candidate_masks[0].astype(
                bool
            )

        else:

            # Prefer the smallest mask containing
            # the clicked point. This generally gives
            # a more object-specific selection than
            # choosing a large enclosing region.
            valid_candidates.sort(
                key=lambda item: item[0]
            )

            selected = valid_candidates[0][2]

        return {
            "label": label,
            "confidence": 1.0,
            "point": [
                x,
                y,
            ],
            "mask": selected,
        }
    
    def unload(self):
        """Release SAM 2.1 resources."""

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

        print("SAM 2.1 unloaded and GPU memory released.")