from pathlib import Path
from typing import Dict

from .automatic_scene import AutomaticSceneAnalyzer


class SceneAnalysisService:
    """
    Compatibility wrapper for the scene-analysis system.

    The canonical Component 2 pipeline is now handled by
    AutomaticSceneAnalyzer:

        Image
          |
          v
        RAM++
          |
          v
        Semantic Vocabulary
          |
          v
        Grounding DINO
          |
          v
        SAM 2
          |
          v
        Mask Refinement
          |
          v
        Automatic SAM Proposals
          |
          v
        Unlabeled Regions

    The previous manual-label workflow is intentionally no longer
    the primary analysis path.
    """

    def __init__(self):

        self.analyzer = AutomaticSceneAnalyzer()

    def analyze(
        self,
        image_path: str | Path,
        labels=None,
    ) -> Dict:
        """
        Run automatic scene analysis.

        `labels` is retained only for backward compatibility with
        older code that called:

            analyze(image_path, labels)

        The new automatic pipeline does not require labels because
        RAM++ discovers semantic concepts automatically.
        """

        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        if labels:
            print(
                "Note: manual labels were supplied, "
                "but the automatic scene-analysis pipeline "
                "uses RAM++ semantic discovery instead."
            )

        return self.analyzer.analyze(
            image_path
        )

    def close(self):
        """
        Ensure all model resources are released.
        """

        self.analyzer.unload()