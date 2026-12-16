from typing import List, Dict


class UnlabeledRegionManager:
    """
    Manages SAM 2 automatic proposals that could not
    be assigned reliable semantic labels.

    These regions are deliberately kept unlabeled.
    """

    def __init__(
        self,
        iou_threshold: float = 0.50,
    ):

        self.iou_threshold = (
            iou_threshold
        )

    @staticmethod
    def bbox_iou(
        box_a: List[float],
        box_b: List[float],
    ) -> float:

        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)

        iw = max(
            0.0,
            ix2 - ix1,
        )

        ih = max(
            0.0,
            iy2 - iy1,
        )

        intersection = (
            iw * ih
        )

        area_a = (
            max(
                0.0,
                ax2 - ax1,
            )
            *
            max(
                0.0,
                ay2 - ay1,
            )
        )

        area_b = (
            max(
                0.0,
                bx2 - bx1,
            )
            *
            max(
                0.0,
                by2 - by1,
            )
        )

        union = (
            area_a
            + area_b
            - intersection
        )

        if union <= 0:
            return 0.0

        return (
            intersection
            / union
        )

    def filter_against_objects(
        self,
        proposals: List[Dict],
        objects: List[Dict],
    ) -> List[Dict]:

        """
        Keep only proposals that do not substantially
        overlap an already-known semantic object.
        """

        remaining = []

        for proposal in proposals:

            proposal_bbox = proposal[
                "bbox"
            ]

            overlaps_known_object = False

            for obj in objects:

                object_bbox = obj[
                    "bbox"
                ]

                iou = self.bbox_iou(
                    proposal_bbox,
                    object_bbox,
                )

                if (
                    iou
                    >= self.iou_threshold
                ):

                    overlaps_known_object = True
                    break

            if overlaps_known_object:
                continue

            remaining.append(
                proposal
            )

        return remaining

    def make_unlabeled_regions(
        self,
        proposals: List[Dict],
    ) -> List[Dict]:

        regions = []

        for index, proposal in enumerate(
            proposals
        ):

            regions.append(
                {
                    "region_id": (
                        f"region-{index + 1:03d}"
                    ),

                    "semantic_label": None,

                    "semantic_type": (
                        "unlabeled_region"
                    ),

                    "semantic_source": None,

                    "proposal_source": (
                        "SAM2_auto"
                    ),

                    "confidence": (
                        proposal.get(
                            "score"
                        )
                    ),

                    "bbox": proposal[
                        "bbox"
                    ],

                    "area": proposal.get(
                        "area"
                    ),

                    "editable": False,

                    "requires_user_selection": (
                        True
                    ),
                }
            )

        return regions