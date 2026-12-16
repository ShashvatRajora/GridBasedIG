from typing import Dict, List

import numpy as np


class ProposalFilter:
    """
    Filters SAM automatic-mask proposals using geometric quality,
    overlap, containment, and scale.

    This stage does NOT assign semantic labels.
    """

    def __init__(
        self,
        min_area: int = 150,
        max_area_ratio: float = 0.70,
        min_fill_ratio: float = 0.08,
        duplicate_iou: float = 0.85,
        containment_threshold: float = 0.95,
        max_candidates: int = 30,
    ):
        self.min_area = min_area
        self.max_area_ratio = max_area_ratio
        self.min_fill_ratio = min_fill_ratio
        self.duplicate_iou = duplicate_iou
        self.containment_threshold = containment_threshold
        self.max_candidates = max_candidates

    # --------------------------------------------------
    # Geometry
    # --------------------------------------------------

    @staticmethod
    def mask_iou(
        mask_a: np.ndarray,
        mask_b: np.ndarray,
    ) -> float:

        a = mask_a.astype(bool)
        b = mask_b.astype(bool)

        intersection = np.logical_and(a, b).sum()
        union = np.logical_or(a, b).sum()

        if union == 0:
            return 0.0

        return float(intersection / union)

    @staticmethod
    def containment(
        smaller: np.ndarray,
        larger: np.ndarray,
    ) -> float:

        small = smaller.astype(bool)
        large = larger.astype(bool)

        small_area = small.sum()

        if small_area == 0:
            return 0.0

        intersection = np.logical_and(
            small,
            large,
        ).sum()

        return float(
            intersection / small_area
        )

    @staticmethod
    def bbox_area(
        bbox: List[int],
    ) -> int:

        x1, y1, x2, y2 = bbox

        width = max(0, x2 - x1)
        height = max(0, y2 - y1)

        return width * height

    # --------------------------------------------------
    # Quality score
    # --------------------------------------------------

    def quality_score(
        self,
        proposal: Dict,
        image_shape,
    ) -> float:

        image_height, image_width = image_shape[:2]
        image_area = image_height * image_width

        area = proposal["area"]
        bbox_area = self.bbox_area(
            proposal["bbox"]
        )

        if bbox_area == 0:
            return 0.0

        # How efficiently the mask fills its bbox.
        fill_ratio = area / bbox_area

        # Prefer masks that are neither microscopic nor
        # almost the entire image.
        area_ratio = area / image_area

        if area_ratio < 0.001:
            scale_score = 0.2

        elif area_ratio > 0.60:
            scale_score = 0.2

        else:
            scale_score = 1.0

        fill_score = min(
            fill_ratio / 0.50,
            1.0,
        )

        sam_score = float(
            proposal.get("score", 0.0)
        )

        # Combined quality.
        score = (
            0.45 * sam_score
            + 0.35 * fill_score
            + 0.20 * scale_score
        )

        return float(score)

    # --------------------------------------------------
    # Initial filtering
    # --------------------------------------------------

    def filter_basic(
        self,
        proposals: List[Dict],
        image_shape,
    ) -> List[Dict]:

        image_height, image_width = image_shape[:2]
        image_area = image_height * image_width

        max_area = (
            image_area * self.max_area_ratio
        )

        candidates = []

        for proposal in proposals:

            area = proposal["area"]

            if area < self.min_area:
                continue

            if area > max_area:
                continue

            bbox_area = self.bbox_area(
                proposal["bbox"]
            )

            if bbox_area == 0:
                continue

            fill_ratio = (
                area / bbox_area
            )

            if fill_ratio < self.min_fill_ratio:
                continue

            proposal = proposal.copy()

            proposal["fill_ratio"] = fill_ratio

            proposal["quality_score"] = (
                self.quality_score(
                    proposal,
                    image_shape,
                )
            )

            candidates.append(proposal)

        return candidates

    # --------------------------------------------------
    # Duplicate suppression
    # --------------------------------------------------

    def suppress_duplicates(
        self,
        proposals: List[Dict],
    ) -> List[Dict]:

        proposals = sorted(
            proposals,
            key=lambda p: p["quality_score"],
            reverse=True,
        )

        kept = []

        for proposal in proposals:

            redundant = False

            for existing in kept:

                iou = self.mask_iou(
                    proposal["mask"],
                    existing["mask"],
                )

                if iou >= self.duplicate_iou:
                    redundant = True
                    break

            if not redundant:
                kept.append(proposal)

        return kept

    # --------------------------------------------------
    # Nested masks
    # --------------------------------------------------

    def suppress_redundant_nested(
        self,
        proposals: List[Dict],
    ) -> List[Dict]:

        proposals = sorted(
            proposals,
            key=lambda p: p["area"],
        )

        kept = []

        for proposal in proposals:

            redundant = False

            for existing in kept:

                # Is the current mask almost completely
                # contained inside the existing mask?
                containment = self.containment(
                    proposal["mask"],
                    existing["mask"],
                )

                if containment >= self.containment_threshold:

                    iou = self.mask_iou(
                        proposal["mask"],
                        existing["mask"],
                    )

                    # Only remove it if it is effectively
                    # the same region.
                    if iou >= self.duplicate_iou:
                        redundant = True
                        break

            if not redundant:
                kept.append(proposal)

        return kept

    # --------------------------------------------------
    # Final ranking
    # --------------------------------------------------

    def rank(
        self,
        proposals: List[Dict],
    ) -> List[Dict]:

        proposals = sorted(
            proposals,
            key=lambda p: p["quality_score"],
            reverse=True,
        )

        return proposals[:self.max_candidates]

    # --------------------------------------------------
    # Complete pipeline
    # --------------------------------------------------

    def filter(
        self,
        proposals: List[Dict],
        image_shape,
    ) -> List[Dict]:

        print(
            f"Initial proposals: {len(proposals)}"
        )

        # 1. Basic geometric filtering.
        candidates = self.filter_basic(
            proposals,
            image_shape,
        )

        print(
            f"After geometric filtering: "
            f"{len(candidates)}"
        )

        # 2. Remove near-identical masks.
        candidates = self.suppress_duplicates(
            candidates
        )

        print(
            f"After duplicate suppression: "
            f"{len(candidates)}"
        )

        # 3. Remove genuinely redundant nested masks.
        candidates = self.suppress_redundant_nested(
            candidates
        )

        print(
            f"After nested suppression: "
            f"{len(candidates)}"
        )

        # 4. Rank candidates.
        candidates = self.rank(
            candidates
        )

        print(
            f"After candidate ranking: "
            f"{len(candidates)}"
        )

        # 5. Stable proposal IDs.
        for index, proposal in enumerate(
            candidates
        ):

            proposal["candidate_id"] = (
                f"candidate-{index + 1:04d}"
            )

        return candidates