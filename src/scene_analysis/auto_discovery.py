import gc
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from transformers import pipeline

from .config import (
    SAM2_MODEL,
    AUTO_MASK_POINTS_PER_BATCH,
    AUTO_MASK_PRED_IOU_THRESHOLD,
    AUTO_MASK_STABILITY_THRESHOLD,
)


class AutomaticObjectDiscovery:

    def __init__(self):
        self.generator = None
        self.device = 0 if torch.cuda.is_available() else -1
        self.loaded = False

    def load(self):
        if self.loaded:
            return

        print(f"Loading automatic mask generator: {SAM2_MODEL}")

        self.generator = pipeline(
            "mask-generation",
            model=SAM2_MODEL,
            device=self.device,
        )

        self.loaded = True

        print("Automatic SAM 2.1 mask generator loaded.")

    def discover(
        self,
        image: Image.Image,
    ) -> List[Dict]:

        if not self.loaded:
            self.load()

        image = image.convert("RGB")

        outputs = self.generator(
            image,
            points_per_batch=AUTO_MASK_POINTS_PER_BATCH,
            pred_iou_thresh=AUTO_MASK_PRED_IOU_THRESHOLD,
            stability_score_thresh=AUTO_MASK_STABILITY_THRESHOLD,
        )

        masks = outputs.get("masks", [])
        scores = outputs.get("scores", [])

        results = []

        for index, mask in enumerate(masks):

            if torch.is_tensor(mask):
                mask = mask.cpu().numpy()

            mask = np.asarray(mask).astype(bool)

            if mask.ndim > 2:
                mask = np.squeeze(mask)

            ys, xs = np.where(mask)

            if len(xs) == 0:
                continue

            x1 = int(xs.min())
            y1 = int(ys.min())
            x2 = int(xs.max()) + 1
            y2 = int(ys.max()) + 1

            score = (
                float(scores[index])
                if index < len(scores)
                else 0.0
            )

            results.append(
                {
                    "proposal_id": f"proposal-{index + 1:04d}",
                    "mask": mask,
                    "bbox": [x1, y1, x2, y2],
                    "score": score,
                    "area": int(mask.sum()),
                }
            )

        return results

    def unload(self):

        if self.generator is not None:
            del self.generator

        self.generator = None
        self.loaded = False

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

        print(
            "Automatic SAM 2.1 generator unloaded "
            "and GPU memory released."
        )