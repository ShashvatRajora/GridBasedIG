import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import numpy as np
from PIL import Image

from .automatic_detector import AutomaticObjectDetector
from .auto_discovery import AutomaticObjectDiscovery
from .config import STORAGE_DIR
from .mask_refiner import MaskRefiner
from .proposal_filter import ProposalFilter
from .segmenter import ObjectSegmenter
from .unlabeled_regions import UnlabeledRegionManager


class AutomaticSceneAnalyzer:
    """
    Complete automatic scene analysis pipeline.

    Pipeline:

        Parent Image
            |
            +--> RAM++ semantic vocabulary
            |
            +--> Grounding DINO semantic objects
            |
            +--> SAM 2 targeted masks
            |
            +--> Mask refinement
            |
            +--> SAM 2 automatic proposals
                    |
                    +--> Proposal filtering
                    |
                    +--> Remove known-object overlap
                    |
                    +--> Unlabeled regions

    Every image receives its own scene directory:

        storage/
            scene_analysis/
                <scene_id>/
                    automatic_scene.json
                    ram_tags.json
                    semantic_vocabulary.json
                    masks/
                    proposals/

    This prevents different images from overwriting one another.
    """

    def __init__(self):

        # =========================================================
        # Models / processing components
        # =========================================================

        self.detector = AutomaticObjectDetector()

        self.segmenter = ObjectSegmenter()

        self.refiner = MaskRefiner()

        self.auto_discovery = AutomaticObjectDiscovery()

        self.proposal_filter = ProposalFilter()

        self.unlabeled_manager = UnlabeledRegionManager(
            iou_threshold=0.50
        )

        # =========================================================
        # Current scene state
        # =========================================================

        self.current_scene_id = None
        self.current_scene_dir = None
        self.current_masks_dir = None
        self.current_proposals_dir = None

    # =========================================================
    # SCENE DIRECTORY
    # =========================================================

    def create_scene_directory(self):
        """
        Create a unique directory for the current analysis.

        Example:

            storage/
                scene_analysis/
                    scene_20261005T183000Z_a1b2c3d4/
        """

        timestamp = datetime.now(
            timezone.utc
        ).strftime(
            "%Y%m%dT%H%M%SZ"
        )

        short_uuid = uuid.uuid4().hex[:8]

        scene_id = (
            f"scene_{timestamp}_{short_uuid}"
        )

        output_dir = (
            Path(STORAGE_DIR)
            / "scene_analysis"
            / scene_id
        )

        masks_dir = output_dir / "masks"

        proposals_dir = output_dir / "proposals"

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        masks_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        proposals_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.current_scene_id = scene_id
        self.current_scene_dir = output_dir
        self.current_masks_dir = masks_dir
        self.current_proposals_dir = proposals_dir

        return (
            scene_id,
            output_dir,
            masks_dir,
            proposals_dir,
        )

    # =========================================================
    # HELPERS
    # =========================================================

    @staticmethod
    def save_mask(
        mask: np.ndarray,
        path: Path,
    ):
        """
        Save a boolean segmentation mask as PNG.
        """

        mask = np.asarray(mask).astype(bool)

        image = Image.fromarray(
            mask.astype(np.uint8) * 255
        )

        image.save(path)

    @staticmethod
    def save_json(
        data: Dict,
        path: Path,
    ):
        """
        Save a dictionary as formatted JSON.
        """

        with open(
            path,
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                data,
                f,
                indent=2,
                ensure_ascii=False,
            )

    # =========================================================
    # MAIN ANALYSIS
    # =========================================================

    def analyze(
        self,
        image_path,
    ) -> Dict:
        """
        Run complete automatic scene analysis.

        Supports:

            - PIL Image
            - image file path
        """

        # ---------------------------------------------------------
        # Load image
        # ---------------------------------------------------------

        if isinstance(
            image_path,
            Image.Image,
        ):

            image = image_path.convert("RGB")

            source_path = None

            source_name = None

        else:

            image_path = Path(image_path)

            image = Image.open(
                image_path
            ).convert("RGB")

            source_path = str(
                image_path
            )

            source_name = image_path.name

        # ---------------------------------------------------------
        # Create unique scene directory
        # ---------------------------------------------------------

        (
            scene_id,
            output_dir,
            masks_dir,
            proposals_dir,
        ) = self.create_scene_directory()

        print()
        print("=" * 70)
        print("AUTOMATIC SCENE ANALYSIS")
        print("=" * 70)

        print(
            f"Scene ID: {scene_id}"
        )

        print(
            f"Image size: "
            f"{image.width}x{image.height}"
        )

        print(
            f"Scene directory: "
            f"{output_dir}"
        )

        try:

            # =====================================================
            # STEP 1
            # SEMANTIC DISCOVERY
            # =====================================================

            print(
                "\nSTEP 1 — semantic discovery"
            )

            semantic_result = (
                self.detector.detect(
                    image
                )
            )

            objects = semantic_result.get(
                "objects",
                [],
            )

            stuff = semantic_result.get(
                "stuff",
                [],
            )

            ram_tags = semantic_result.get(
                "ram_tags",
                [],
            )

            semantic_vocabulary = (
                semantic_result.get(
                    "semantic_vocabulary",
                    {},
                )
            )

            print(
                f"Semantic objects discovered: "
                f"{len(objects)}"
            )

            print(
                f"Scene stuff discovered: "
                f"{len(stuff)}"
            )

            # -----------------------------------------------------
            # Save RAM++ information
            # -----------------------------------------------------

            self.save_json(
                {
                    "scene_id": scene_id,
                    "source_image": source_name,
                    "tags": ram_tags,
                },
                output_dir / "ram_tags.json",
            )

            # -----------------------------------------------------
            # Save semantic vocabulary
            # -----------------------------------------------------

            self.save_json(
                {
                    "scene_id": scene_id,
                    "source_image": source_name,
                    **semantic_vocabulary,
                },
                output_dir
                / "semantic_vocabulary.json",
            )

            # =====================================================
            # STEP 2
            # TARGETED SAM SEGMENTATION
            # =====================================================

            print(
                "\nSTEP 2 — SAM 2 targeted segmentation"
            )

            segmented_objects = (
                self.segmenter.segment(
                    image,
                    objects,
                )
            )

            print(
                f"Targeted masks generated: "
                f"{len(segmented_objects)}"
            )

            # =====================================================
            # STEP 3
            # MASK REFINEMENT
            # =====================================================

            print(
                "\nSTEP 3 — mask refinement"
            )

            final_objects = []

            for index, obj in enumerate(
                segmented_objects
            ):

                raw_mask = np.asarray(
                    obj["mask"]
                ).astype(bool)

                refined_mask = (
                    self.refiner.refine(
                        raw_mask
                    )
                )

                label = obj.get(
                    "label",
                    obj.get(
                        "semantic_label",
                        "unknown",
                    ),
                )

                object_id = obj.get(
                    "object_id",
                    f"{label}-{index + 1:02d}",
                )

                mask_filename = (
                    f"{object_id}.png"
                )

                mask_path = (
                    masks_dir
                    / mask_filename
                )

                self.save_mask(
                    refined_mask,
                    mask_path,
                )

                final_objects.append(
                    {
                        "object_id": object_id,

                        "semantic_label": label,

                        # Compatibility alias
                        "label": label,

                        "confidence": obj[
                            "confidence"
                        ],

                        "bbox": obj[
                            "bbox"
                        ],

                        "semantic_type": obj.get(
                            "semantic_type",
                            "object",
                        ),

                        "semantic_source": obj.get(
                            "semantic_source",
                            "RAM++ + GroundingDINO",
                        ),

                        "localization_source": obj.get(
                            "localization_source",
                            "GroundingDINO",
                        ),

                        "editable": obj.get(
                            "editable",
                            True,
                        ),

                        # Always use a portable path.
                        "mask_file": (
                            f"masks/{mask_filename}"
                        ),

                        "raw_mask_pixels": int(
                            raw_mask.sum()
                        ),

                        "mask_pixels": int(
                            refined_mask.sum()
                        ),
                    }
                )

                print(
                    f"  {label}: "
                    f"{raw_mask.sum()} -> "
                    f"{refined_mask.sum()}"
                )

            # =====================================================
            # STEP 4
            # AUTOMATIC SAM PROPOSALS
            # =====================================================

            print(
                "\nSTEP 4 — SAM 2 automatic "
                "fallback discovery"
            )

            proposals = (
                self.auto_discovery.discover(
                    image
                )
            )

            print(
                f"Raw SAM proposals: "
                f"{len(proposals)}"
            )

            # =====================================================
            # STEP 5
            # PROPOSAL FILTERING
            # =====================================================

            print(
                "\nSTEP 5 — proposal filtering"
            )

            filtered_proposals = (
                self.proposal_filter.filter(
                    proposals,
                    np.asarray(
                        image
                    ).shape,
                )
            )

            print(
                f"Filtered proposals: "
                f"{len(filtered_proposals)}"
            )

            # =====================================================
            # STEP 6
            # KNOWN-OBJECT FILTERING
            # =====================================================

            print(
                "\nSTEP 6 — known-object filtering"
            )

            unknown_proposals = (
                self.unlabeled_manager
                .filter_against_objects(
                    filtered_proposals,
                    final_objects,
                )
            )

            print(
                f"Unlabeled proposals after "
                f"known-object filtering: "
                f"{len(unknown_proposals)}"
            )

            # =====================================================
            # STEP 7
            # UNLABELED REGIONS
            # =====================================================

            print(
                "\nSTEP 7 — unlabeled region creation"
            )

            unlabeled_regions = (
                self.unlabeled_manager
                .make_unlabeled_regions(
                    unknown_proposals
                )
            )

            for region in unlabeled_regions:

                region.setdefault(
                    "semantic_label",
                    None,
                )

            # =====================================================
            # STEP 8
            # SAVE PROPOSAL MASKS
            # =====================================================

            for region, proposal in zip(
                unlabeled_regions,
                unknown_proposals,
            ):

                region_id = region[
                    "region_id"
                ]

                filename = (
                    f"{region_id}.png"
                )

                mask_path = (
                    proposals_dir
                    / filename
                )

                self.save_mask(
                    proposal["mask"],
                    mask_path,
                )

                region["mask_file"] = (
                    f"proposals/{filename}"
                )

                region["proposal_id"] = (
                    proposal.get(
                        "proposal_id"
                    )
                )

                region["candidate_id"] = (
                    proposal.get(
                        "candidate_id"
                    )
                )

                region["quality_score"] = (
                    proposal.get(
                        "quality_score"
                    )
                )

                region["fill_ratio"] = (
                    proposal.get(
                        "fill_ratio"
                    )
                )

            # =====================================================
            # STEP 9
            # SCENE JSON
            # =====================================================

            scene = {

                "scene_id": scene_id,

                "image": {
                    "source": source_path,
                    "filename": source_name,
                    "width": image.width,
                    "height": image.height,
                },

                "objects": final_objects,

                "stuff": stuff,

                "unlabeled_regions":
                    unlabeled_regions,

                # Keep the semantic information available
                # directly in the final scene file.
                "ram_tags": ram_tags,

                "semantic_vocabulary":
                    semantic_vocabulary,

                "analysis": {

                    "semantic_objects": len(
                        final_objects
                    ),

                    "semantic_stuff": len(
                        stuff
                    ),

                    "raw_sam_proposals": len(
                        proposals
                    ),

                    "filtered_sam_proposals": len(
                        filtered_proposals
                    ),

                    "unlabeled_regions": len(
                        unlabeled_regions
                    ),

                    "proposal_filter": {

                        "min_area":
                            self.proposal_filter.min_area,

                        "max_area_ratio":
                            self.proposal_filter.max_area_ratio,

                        "min_fill_ratio":
                            self.proposal_filter.min_fill_ratio,

                        "duplicate_iou":
                            self.proposal_filter.duplicate_iou,

                        "containment_threshold":
                            self.proposal_filter.containment_threshold,

                        "max_candidates":
                            self.proposal_filter.max_candidates,
                    },
                },

                "paths": {
                    "scene_directory": str(
                        output_dir
                    ),
                    "masks_directory": "masks",
                    "proposals_directory": "proposals",
                    "ram_tags": "ram_tags.json",
                    "semantic_vocabulary":
                        "semantic_vocabulary.json",
                    "scene_file":
                        "automatic_scene.json",
                },
            }

            # =====================================================
            # SAVE AUTOMATIC SCENE
            # =====================================================

            output_file = (
                output_dir
                / "automatic_scene.json"
            )

            self.save_json(
                scene,
                output_file,
            )

            # =====================================================
            # FINAL OUTPUT
            # =====================================================

            print(
                "\n" + "=" * 70
            )

            print(
                "FULL SCENE ANALYSIS COMPLETE"
            )

            print("=" * 70)

            print(
                f"Scene ID: "
                f"{scene_id}"
            )

            print(
                f"Objects: "
                f"{len(final_objects)}"
            )

            print(
                f"Stuff: "
                f"{len(stuff)}"
            )

            print(
                f"Raw proposals: "
                f"{len(proposals)}"
            )

            print(
                f"Filtered proposals: "
                f"{len(filtered_proposals)}"
            )

            print(
                f"Unlabeled regions: "
                f"{len(unlabeled_regions)}"
            )

            print(
                f"Output: "
                f"{output_file}"
            )

            return scene

        finally:

            # =====================================================
            # IMPORTANT
            # Always release GPU/model resources.
            #
            # This executes even if:
            #   - RAM++ fails
            #   - Grounding DINO fails
            #   - SAM 2 fails
            #   - proposal generation fails
            #   - JSON saving fails
            # =====================================================

            self.unload()

    # =========================================================
    # SAVE
    # =========================================================

    def save(
        self,
        scene: Dict,
        image=None,
        filename: str = "automatic_scene.json",
        **kwargs,
    ) -> str:
        """
        Save scene analysis.

        Compatibility method for existing test scripts.

        If analyze() has already created a scene directory,
        save() writes into that same scene directory.

        Otherwise a new scene directory is created.
        """

        # ---------------------------------------------------------
        # Use current scene directory if available
        # ---------------------------------------------------------

        if (
            self.current_scene_dir is not None
            and self.current_scene_dir.exists()
        ):

            output_dir = (
                self.current_scene_dir
            )

        else:

            (
                scene_id,
                output_dir,
                _,
                _,
            ) = self.create_scene_directory()

            if "scene_id" not in scene:
                scene["scene_id"] = scene_id

        output_file = (
            output_dir
            / filename
        )

        self.save_json(
            scene,
            output_file,
        )

        print(
            f"Scene saved: "
            f"{output_file}"
        )

        return str(output_file)

    # =========================================================
    # CLEANUP
    # =========================================================

    def unload(self):

        # ---------------------------------------------------------
        # Automatic semantic detector
        # ---------------------------------------------------------

        try:
            self.detector.unload()

        except Exception as exc:

            print(
                f"Automatic detector cleanup warning: "
                f"{exc}"
            )

        # ---------------------------------------------------------
        # Targeted SAM 2
        # ---------------------------------------------------------

        try:
            self.segmenter.unload()

        except Exception as exc:

            print(
                f"SAM 2 segmenter cleanup warning: "
                f"{exc}"
            )

        # ---------------------------------------------------------
        # Automatic SAM 2 discovery
        # ---------------------------------------------------------

        try:
            self.auto_discovery.unload()

        except Exception as exc:

            print(
                f"SAM 2 discovery cleanup warning: "
                f"{exc}"
            )

        # ---------------------------------------------------------
        # Reset scene state
        # ---------------------------------------------------------

        self.current_scene_id = None

        self.current_scene_dir = None

        self.current_masks_dir = None

        self.current_proposals_dir = None

        print(
            "Automatic scene analyzer "
            "resources released."
        )