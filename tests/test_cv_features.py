import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.scene_analysis.cv_features import CVFeatureExtractor


IMAGE_PATH = Path(
    PROJECT_ROOT / "storage" / "parent_20261003T190255Z.png"
)

OUTPUT_DIR = (
    IMAGE_PATH.parent
    / "scene_analysis"
    / IMAGE_PATH.stem
    / "cv_features"
)


def main():

    print("=" * 60)
    print("COMPONENT 2 - CV FEATURE EXTRACTION")
    print("=" * 60)

    extractor = CVFeatureExtractor()

    features = extractor.extract(
        IMAGE_PATH
    )

    extractor.save_features(
        features,
        OUTPUT_DIR,
    )

    print()
    print("Generated:")
    print("  - denoised.png")
    print("  - edges_canny.png")
    print("  - edges_sobel.png")
    print("  - edges_laplacian.png")
    print("  - local_contrast.png")

    print()
    print("CV feature extraction completed.")


if __name__ == "__main__":
    main()