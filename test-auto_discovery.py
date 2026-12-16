from pathlib import Path

import numpy as np
from PIL import Image

from src.scene_analysis.auto_discovery import (
    AutomaticObjectDiscovery,
)


IMAGE_PATH = Path(
    r"D:\GridBasedIG\storage\parent_20261003T190255Z.png"
)


def main():

    print("=" * 60)
    print("AUTOMATIC OBJECT DISCOVERY TEST")
    print("=" * 60)

    image = Image.open(
        IMAGE_PATH
    ).convert("RGB")

    discovery = AutomaticObjectDiscovery()

    try:

        discovery.load()

        proposals = discovery.discover(
            image
        )

        print()
        print("=" * 60)
        print("DISCOVERY RESULTS")
        print("=" * 60)

        print(
            f"Total proposals: {len(proposals)}"
        )

        for proposal in proposals:

            print(
                f"{proposal['proposal_id']} | "
                f"score={proposal['score']:.4f} | "
                f"area={proposal['area']} | "
                f"bbox={proposal['bbox']}"
            )

    finally:

        discovery.unload()

    print()
    print("Automatic discovery test completed.")


if __name__ == "__main__":
    main()