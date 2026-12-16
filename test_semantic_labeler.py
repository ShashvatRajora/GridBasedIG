from pathlib import Path

from PIL import Image

from src.scene_analysis.auto_discovery import (
    AutomaticObjectDiscovery,
)

from src.scene_analysis.proposal_filter import (
    ProposalFilter,
)

from src.scene_analysis.semantic_labeler import (
    SemanticLabeler,
)


IMAGE_PATH = Path(
    r"D:\GridBasedIG\storage\parent_20261003T190255Z.png"
)


def main():

    print("=" * 60)
    print("AUTOMATIC SEMANTIC LABELING TEST")
    print("=" * 60)

    image = Image.open(
        IMAGE_PATH
    ).convert("RGB")

    # --------------------------------------------------
    # 1. Automatic discovery
    # --------------------------------------------------

    discovery = AutomaticObjectDiscovery()

    try:

        discovery.load()

        proposals = discovery.discover(
            image
        )

    finally:

        discovery.unload()

    # --------------------------------------------------
    # 2. Proposal filtering
    # --------------------------------------------------

    proposal_filter = ProposalFilter(
        min_area=150,
        max_area_ratio=0.70,
        min_fill_ratio=0.08,
        duplicate_iou=0.85,
        containment_threshold=0.95,
        max_candidates=30,
    )

    candidates = proposal_filter.filter(
        proposals,
        image.size[::-1],
    )

    # --------------------------------------------------
    # 3. Semantic labeling
    # --------------------------------------------------

    labeler = SemanticLabeler()

    try:

        labeler.load()

        labeled = labeler.label_candidates(
            image=image,
            candidates=candidates,
        )

    finally:

        labeler.unload()

    # --------------------------------------------------
    # 4. Results
    # --------------------------------------------------

    print()
    print("=" * 60)
    print("SEMANTIC RESULTS")
    print("=" * 60)

    for item in labeled:

        print(
            f"{item['candidate_id']} | "
            f"area={item['area']} | "
            f"description={item['description']}"
        )

    print()
    print(
        f"Candidates labeled: "
        f"{len(labeled)}"
    )


if __name__ == "__main__":
    main()