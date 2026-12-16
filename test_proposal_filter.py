from pathlib import Path

from PIL import Image

from src.scene_analysis.auto_discovery import (
    AutomaticObjectDiscovery,
)

from src.scene_analysis.proposal_filter import (
    ProposalFilter,
)


IMAGE_PATH = Path(
    r"D:\GridBasedIG\storage\parent_20261003T190255Z.png"
)


def main():

    print("=" * 60)
    print("AUTOMATIC PROPOSAL FILTER TEST")
    print("=" * 60)

    image = Image.open(
        IMAGE_PATH
    ).convert("RGB")

    # --------------------------------------------------
    # Automatic discovery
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
    # Filtering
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
    # Results
    # --------------------------------------------------

    print()
    print("=" * 60)
    print("FINAL CANDIDATES")
    print("=" * 60)

    for candidate in candidates:

        print(
            f"{candidate['candidate_id']} | "
            f"score={candidate['score']:.4f} | "
            f"area={candidate['area']} | "
            f"bbox={candidate['bbox']}"
        )

    print()
    print(
        f"Final candidate count: "
        f"{len(candidates)}"
    )

    print()
    print("Proposal filtering completed.")


if __name__ == "__main__":
    main()