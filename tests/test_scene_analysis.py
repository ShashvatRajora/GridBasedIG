from pathlib import Path
import json

from src.scene_analysis.service import SceneAnalysisService


IMAGE_PATH = Path(
    Path(__file__).resolve().parents[1]
    / "storage"
    / "parent_20261003T190255Z.png"
)


LABELS = [
    "person",
    "apple",
    "cup",
    "basket",
    "table",
    "chair",
    "tree",
    "car",
    "dog",
    "cat",
]


def main():

    print("=" * 60)
    print("COMPONENT 2 - SCENE ANALYSIS")
    print("=" * 60)

    service = SceneAnalysisService()

    try:

        scene = service.analyze(
            image_path=IMAGE_PATH,
            labels=LABELS,
        )

        print()
        print("=" * 60)
        print("SCENE OBJECTS")
        print("=" * 60)

        for obj in scene["objects"]:

            print(
                f"{obj['object_id']} | "
                f"label={obj['label']} | "
                f"confidence={obj['confidence']:.4f} | "
                f"pixels={obj['mask_pixels']}"
            )

        print()
        print("=" * 60)
        print("SCENE JSON")
        print("=" * 60)

        print(
            json.dumps(
                scene,
                indent=2,
            )
        )

    finally:

        service.close()


if __name__ == "__main__":
    main()