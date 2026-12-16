from typing import Dict, List

import cv2
import numpy as np


class MaskRefiner:
    """
    Refines segmentation masks produced by SAM 2.

    Responsibilities:
        - Remove tiny isolated regions
        - Fill small holes
        - Smooth mask boundaries
        - Preserve the main object region

    This module does NOT discover new objects.
    """

    def __init__(
        self,
        min_component_area: int = 25,
        hole_area: int = 25,
        morph_kernel_size: int = 3,
    ):
        self.min_component_area = min_component_area
        self.hole_area = hole_area

        # Ensure the kernel size is odd.
        if morph_kernel_size % 2 == 0:
            morph_kernel_size += 1

        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (
                morph_kernel_size,
                morph_kernel_size,
            ),
        )

    def remove_small_components(
        self,
        mask: np.ndarray,
    ) -> np.ndarray:
        """
        Remove small disconnected foreground components.
        """

        binary = (mask > 0).astype(np.uint8)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary,
            connectivity=8,
        )

        refined = np.zeros_like(binary)

        for label_id in range(1, num_labels):

            area = stats[label_id, cv2.CC_STAT_AREA]

            if area >= self.min_component_area:
                refined[labels == label_id] = 1

        return refined

    def fill_small_holes(
        self,
        mask: np.ndarray,
    ) -> np.ndarray:
        """
        Fill small holes inside a foreground mask.

        Large background regions are preserved.
        """

        binary = (mask > 0).astype(np.uint8)

        inverted = 1 - binary

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            inverted,
            connectivity=8,
        )

        refined = binary.copy()

        for label_id in range(1, num_labels):

            area = stats[label_id, cv2.CC_STAT_AREA]

            if area <= self.hole_area:
                refined[labels == label_id] = 1

        return refined

    def smooth_boundary(
        self,
        mask: np.ndarray,
    ) -> np.ndarray:
        """
        Perform very light morphological cleanup.
        """

        binary = (mask > 0).astype(np.uint8)

        # Closing fills tiny gaps.
        closed = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            self.kernel,
        )

        # Opening removes tiny boundary noise.
        opened = cv2.morphologyEx(
            closed,
            cv2.MORPH_OPEN,
            self.kernel,
        )

        return opened

    def refine(
        self,
        mask: np.ndarray,
    ) -> np.ndarray:
        """
        Run the complete mask refinement pipeline.
        """

        if mask is None:
            raise ValueError("Mask cannot be None.")

        if mask.ndim != 2:
            raise ValueError(
                f"Expected a 2D mask, got shape {mask.shape}"
            )

        refined = (mask > 0).astype(np.uint8)

        # 1. Remove isolated noise.
        refined = self.remove_small_components(
            refined
        )

        # 2. Fill small internal holes.
        refined = self.fill_small_holes(
            refined
        )

        # 3. Smooth the boundary.
        refined = self.smooth_boundary(
            refined
        )

        return refined

    def refine_results(
        self,
        results: List[Dict],
    ) -> List[Dict]:
        """
        Refine all masks returned by ObjectSegmenter.

        The original result information is preserved.
        """

        refined_results = []

        for result in results:

            refined = self.refine(
                result["mask"]
            )

            updated = result.copy()

            updated["mask"] = refined
            updated["original_mask"] = result["mask"]

            refined_results.append(updated)

        return refined_results