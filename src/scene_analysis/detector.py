from typing import List, Dict

import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection,
)

from .config import (
    GROUNDING_DINO_MODEL,
    OBJECT_CONFIDENCE_THRESHOLD,
    TEXT_CONFIDENCE_THRESHOLD,
    MAX_OBJECTS,
)


class ObjectDetector:
    """
    Component 2 object detection stage.

    Uses Grounding DINO to detect objects from a text vocabulary.
    """

    def __init__(self):
        self.processor = None
        self.model = None
        self.loaded = False

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    def load(self):
        if self.loaded:
            print("Object detector already loaded.")
            return

        print("=" * 60)
        print("Loading Grounding DINO")
        print("=" * 60)
        print(f"Model: {GROUNDING_DINO_MODEL}")
        print(f"Device: {self.device}")
        print()

        self.processor = AutoProcessor.from_pretrained(
            GROUNDING_DINO_MODEL
        )

        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            GROUNDING_DINO_MODEL
        )

        self.model.to(self.device)
        self.model.eval()

        self.loaded = True

        print("Grounding DINO loaded successfully.")
        print()

    def detect(
        self,
        image: Image.Image,
        labels: List[str],
    ) -> List[Dict]:

        if not self.loaded:
            raise RuntimeError(
                "Object detector is not loaded. "
                "Call load() first."
            )

        if not labels:
            raise ValueError(
                "At least one object label is required."
            )

        # Grounding DINO expects text prompts.
        # We pass each possible object as a separate phrase.
        text_prompt = ". ".join(labels) + "."

        inputs = self.processor(
            images=image,
            text=text_prompt,
            return_tensors="pt",
        )

        inputs = {
            key: value.to(self.device)
            if hasattr(value, "to")
            else value
            for key, value in inputs.items()
        }

        with torch.inference_mode():
            outputs = self.model(**inputs)

        target_sizes = torch.tensor(
            [image.size[::-1]],
            device=self.device,
        )

        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=OBJECT_CONFIDENCE_THRESHOLD,
            text_threshold=TEXT_CONFIDENCE_THRESHOLD,
            target_sizes=target_sizes,
        )[0]

        detections = []

        boxes = results["boxes"].detach().cpu()
        scores = results["scores"].detach().cpu()
        detected_labels = results["labels"]

        for box, score, label in zip(
            boxes,
            scores,
            detected_labels,
        ):
            if len(detections) >= MAX_OBJECTS:
                break

            x1, y1, x2, y2 = box.tolist()

            # Clamp coordinates to image boundaries.
            x1 = max(0, min(x1, image.width))
            y1 = max(0, min(y1, image.height))
            x2 = max(0, min(x2, image.width))
            y2 = max(0, min(y2, image.height))

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append(
                {
                    "label": str(label),
                    "confidence": round(
                        float(score),
                        4,
                    ),
                    "bbox": [
                        round(x1, 2),
                        round(y1, 2),
                        round(x2, 2),
                        round(y2, 2),
                    ],
                }
            )

        return detections

    def unload(self):
        if self.model is not None:
            del self.model

        self.model = None
        self.processor = None
        self.loaded = False

        import gc

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

        print(
            "Grounding DINO unloaded "
            "and GPU memory released."
        )