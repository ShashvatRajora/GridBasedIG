from pathlib import Path

import cv2
import numpy as np


class CVFeatureExtractor:
    """
    Generates auxiliary computer-vision features from the
    original RGB image.

    These features are NOT replacements for the original image.
    They are additional evidence for later scene analysis.
    """

    def __init__(self):
        pass

    def extract(self, image_path: str | Path):
        image_path = Path(image_path)

        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(
                f"Could not load image: {image_path}"
            )

        # OpenCV loads BGR
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # --------------------------------------------------
        # 1. Denoising
        # --------------------------------------------------

        denoised = cv2.bilateralFilter(
            image,
            d=7,
            sigmaColor=50,
            sigmaSpace=50,
        )

        denoised_gray = cv2.cvtColor(
            denoised,
            cv2.COLOR_BGR2GRAY,
        )

        # --------------------------------------------------
        # 2. Canny edge detection
        # --------------------------------------------------

        edges = cv2.Canny(
            denoised_gray,
            threshold1=50,
            threshold2=150,
        )

        # --------------------------------------------------
        # 3. Sobel edges
        # --------------------------------------------------

        sobel_x = cv2.Sobel(
            denoised_gray,
            cv2.CV_64F,
            1,
            0,
            ksize=3,
        )

        sobel_y = cv2.Sobel(
            denoised_gray,
            cv2.CV_64F,
            0,
            1,
            ksize=3,
        )

        sobel_magnitude = cv2.magnitude(
            sobel_x.astype(np.float32),
            sobel_y.astype(np.float32),
        )

        sobel_magnitude = cv2.normalize(
            sobel_magnitude,
            None,
            0,
            255,
            cv2.NORM_MINMAX,
        ).astype(np.uint8)

        # --------------------------------------------------
        # 4. Laplacian
        # --------------------------------------------------

        laplacian = cv2.Laplacian(
            denoised_gray,
            cv2.CV_64F,
        )

        laplacian = cv2.convertScaleAbs(laplacian)

        # --------------------------------------------------
        # 5. Local contrast / CLAHE
        # --------------------------------------------------

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8),
        )

        local_contrast = clahe.apply(
            denoised_gray
        )

        return {
            "original": image,
            "gray": gray,
            "denoised": denoised,
            "edges": edges,
            "sobel": sobel_magnitude,
            "laplacian": laplacian,
            "local_contrast": local_contrast,
        }

    def save_features(
        self,
        features: dict,
        output_dir: str | Path,
    ):
        output_dir = Path(output_dir)
        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        cv2.imwrite(
            str(output_dir / "denoised.png"),
            features["denoised"],
        )

        cv2.imwrite(
            str(output_dir / "edges_canny.png"),
            features["edges"],
        )

        cv2.imwrite(
            str(output_dir / "edges_sobel.png"),
            features["sobel"],
        )

        cv2.imwrite(
            str(output_dir / "edges_laplacian.png"),
            features["laplacian"],
        )

        cv2.imwrite(
            str(output_dir / "local_contrast.png"),
            features["local_contrast"],
        )

        print(f"CV features saved to: {output_dir}")