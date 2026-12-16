from pathlib import Path
from typing import List, Dict

from PIL import Image

from .detector import ObjectDetector
from .ram_tagger import RAMTagger
from .semantic_vocabulary import SemanticVocabularyBuilder


class AutomaticObjectDetector:
    """
    Automatic semantic scene discovery.

    Pipeline:

        Image
          |
          v
        RAM++
          |
          v
        SemanticVocabularyBuilder
          |
          +---- objects/things
          |
          +---- stuff
          |
          +---- attributes
          |
          +---- actions
          |
          +---- context
          |
          v
        Grounding DINO
          |
          v
        Semantic post-processing

    RAM++ is executed for every image. The vocabulary is therefore
    generated dynamically instead of being loaded from a previous
    scene-analysis JSON file.

    Grounding DINO is queried one concept at a time to prevent
    merged multi-label detections.
    """

    def __init__(self):
        self.project_dir = Path(__file__).resolve().parents[2]

        # ---------------------------------------------------------
        # Models
        # ---------------------------------------------------------

        self.ram_tagger = RAMTagger()
        self.detector = ObjectDetector()

        # ---------------------------------------------------------
        # Vocabulary
        # ---------------------------------------------------------

        self.vocabulary_builder = SemanticVocabularyBuilder()

        self.current_vocabulary = None
        self.current_ram_tags = []

    # ---------------------------------------------------------
    # Vocabulary generation
    # ---------------------------------------------------------

    def build_vocabulary(self, image: Image.Image) -> Dict:
        """
        Run RAM++ on the current image and convert the returned
        semantic tags into the project's structured vocabulary.
        """

        print()
        print("=" * 70)
        print("RAM++ SEMANTIC ANALYSIS")
        print("=" * 70)

        ram_tags = self.ram_tagger.tag(image)

        self.current_ram_tags = ram_tags

        print()
        print("Raw RAM++ tags:")

        if ram_tags:
            for tag in ram_tags:
                print(f" - {tag}")
        else:
            print(" - No tags returned.")

        vocabulary = self.vocabulary_builder.build(ram_tags)

        vocabulary_dict = vocabulary.to_dict()

        self.current_vocabulary = vocabulary_dict

        print()
        print("Semantic vocabulary:")

        print(f"Things:     {vocabulary.things}")
        print(f"Stuff:      {vocabulary.stuff}")
        print(f"Attributes: {vocabulary.attributes}")
        print(f"Actions:    {vocabulary.actions}")
        print(f"Context:    {vocabulary.context}")
        print(f"Unknown:    {vocabulary.unknown}")

        return vocabulary_dict

    # ---------------------------------------------------------
    # Grounding candidates
    # ---------------------------------------------------------

    def get_grounding_candidates(
        self,
        vocabulary: Dict,
    ) -> List[str]:
        """
        Select concepts that should be localized by Grounding DINO.

        We intentionally do NOT send every RAM++ tag to DINO.

        Objects/things are the primary localization candidates.
        Unknown concepts are retained because RAM++ may discover
        concepts that are not present in the project's predefined
        vocabulary.

        Stuff, attributes, actions and context are retained as
        semantic scene information but are not automatically
        treated as editable objects.
        """

        things = vocabulary.get("things", [])
        unknown = vocabulary.get("unknown", [])

        candidates = []

        for label in things + unknown:
            label = str(label).strip().lower()

            if not label:
                continue

            if label not in candidates:
                candidates.append(label)

        return candidates

    # ---------------------------------------------------------
    # IoU
    # ---------------------------------------------------------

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

        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)

        intersection = iw * ih

        area_a = (
            max(0.0, ax2 - ax1)
            * max(0.0, ay2 - ay1)
        )

        area_b = (
            max(0.0, bx2 - bx1)
            * max(0.0, by2 - by1)
        )

        union = area_a + area_b - intersection

        if union <= 0:
            return 0.0

        return intersection / union

    # ---------------------------------------------------------
    # Containment
    # ---------------------------------------------------------

    @staticmethod
    def containment_ratio(
        inner: List[float],
        outer: List[float],
    ) -> float:

        ix1, iy1, ix2, iy2 = inner
        ox1, oy1, ox2, oy2 = outer

        ix1 = max(ix1, ox1)
        iy1 = max(iy1, oy1)
        ix2 = min(ix2, ox2)
        iy2 = min(iy2, oy2)

        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)

        intersection = iw * ih

        inner_area = (
            max(0.0, inner[2] - inner[0])
            * max(0.0, inner[3] - inner[1])
        )

        if inner_area <= 0:
            return 0.0

        return intersection / inner_area

    # ---------------------------------------------------------
    # Detection cleanup
    # ---------------------------------------------------------

    def deduplicate_detections(
        self,
        detections: List[Dict],
    ) -> List[Dict]:
        """
        Remove duplicate detections while preserving genuinely
        separate instances.

        Same-label boxes with very high IoU are considered duplicates.
        """

        sorted_detections = sorted(
            detections,
            key=lambda x: x["confidence"],
            reverse=True,
        )

        kept = []

        for detection in sorted_detections:

            duplicate = False

            for existing in kept:

                if (
                    detection["semantic_label"]
                    != existing["semantic_label"]
                ):
                    continue

                iou = self.bbox_iou(
                    detection["bbox"],
                    existing["bbox"],
                )

                if iou >= 0.85:
                    duplicate = True
                    break

            if not duplicate:
                kept.append(detection)

        return kept

    # ---------------------------------------------------------
    # Semantic duplicate suppression
    # ---------------------------------------------------------

    def remove_semantic_duplicates(
        self,
        detections: List[Dict],
    ) -> List[Dict]:
        """
        Remove semantically redundant detections that represent
        essentially the same visual region.

        Example:

            cup
            coffee

        may produce nearly identical boxes.

        The concrete object concept is preferred over a generic
        or contextual concept.
        """

        preferred_labels = {
            "person",
            "people",
            "man",
            "woman",
            "child",

            "dog",
            "cat",
            "bird",
            "horse",

            "apple",
            "banana",
            "orange",
            "fruit",

            "basket",
            "cup",
            "bottle",
            "plate",
            "bowl",
            "fork",
            "knife",
            "spoon",

            "chair",
            "table",
            "bench",

            "car",
            "truck",
            "bus",
            "bicycle",

            "tree",
            "flower",
            "plant",

            "phone",
            "book",
            "bag",
            "ball",
            "umbrella",
        }

        kept = []

        for detection in sorted(
            detections,
            key=lambda x: x["confidence"],
            reverse=True,
        ):

            current_label = (
                detection["semantic_label"]
                .lower()
            )

            suppress = False

            for existing in kept:

                existing_label = (
                    existing["semantic_label"]
                    .lower()
                )

                iou = self.bbox_iou(
                    detection["bbox"],
                    existing["bbox"],
                )

                containment = self.containment_ratio(
                    detection["bbox"],
                    existing["bbox"],
                )

                same_region = (
                    iou >= 0.70
                    or containment >= 0.90
                )

                if not same_region:
                    continue

                # If the existing detection is a known concrete
                # object and the current concept is not, keep the
                # concrete object.
                if (
                    existing_label in preferred_labels
                    and current_label not in preferred_labels
                ):
                    suppress = True
                    break

            if not suppress:
                kept.append(detection)

        return kept

    # ---------------------------------------------------------
    # Automatic detection
    # ---------------------------------------------------------

    def detect(
        self,
        image: Image.Image,
    ) -> Dict:

        image = image.convert("RGB")

        try:
            # -------------------------------------------------
            # 1. RAM++ semantic discovery
            # -------------------------------------------------

            vocabulary = self.build_vocabulary(image)

            candidates = self.get_grounding_candidates(
                vocabulary
            )

            print()
            print("=" * 70)
            print("RAM++ → SEMANTIC VOCABULARY → GROUNDING DINO")
            print("=" * 70)

            print()
            print("Object grounding candidates:")

            if candidates:
                for candidate in candidates:
                    print(f" - {candidate}")
            else:
                print(" - No object candidates found.")

            # -------------------------------------------------
            # 2. Grounding DINO
            # -------------------------------------------------

            self.detector.load()

            all_detections = []

            for label in candidates:

                print()
                print("-" * 70)
                print(f"GROUNDING QUERY: {label}")
                print("-" * 70)

                try:

                    detections = self.detector.detect(
                        image=image,
                        labels=[label],
                    )

                except Exception as exc:

                    print(
                        f"Detection failed for "
                        f"'{label}': {exc}"
                    )

                    continue

                if not detections:
                    print("No detections.")
                    continue

                for detection in detections:

                    detection["semantic_label"] = label

                    detection["semantic_source"] = "RAM++"

                    detection["localization_source"] = (
                        "GroundingDINO"
                    )

                    all_detections.append(
                        detection
                    )

                    print(
                        f"Detected: "
                        f"{label} | "
                        f"confidence="
                        f"{detection['confidence']:.4f} | "
                        f"bbox="
                        f"{detection['bbox']}"
                    )

            # -------------------------------------------------
            # 3. Same-label duplicate removal
            # -------------------------------------------------

            before = len(all_detections)

            all_detections = (
                self.deduplicate_detections(
                    all_detections
                )
            )

            after_same_label = len(
                all_detections
            )

            # -------------------------------------------------
            # 4. Semantic duplicate removal
            # -------------------------------------------------

            all_detections = (
                self.remove_semantic_duplicates(
                    all_detections
                )
            )

            after_semantic = len(
                all_detections
            )

            # -------------------------------------------------
            # 5. Stable IDs within this scene
            # -------------------------------------------------

            label_counts = {}

            for detection in all_detections:

                label = detection[
                    "semantic_label"
                ]

                label_counts[label] = (
                    label_counts.get(label, 0) + 1
                )

                detection["object_id"] = (
                    f"{label}-"
                    f"{label_counts[label]:02d}"
                )

                detection["semantic_type"] = (
                    "object"
                )

                detection["editable"] = True

            # -------------------------------------------------
            # 6. Scene / stuff information
            # -------------------------------------------------

            stuff = vocabulary.get(
                "stuff",
                [],
            )

            attributes = vocabulary.get(
                "attributes",
                [],
            )

            actions = vocabulary.get(
                "actions",
                [],
            )

            context = vocabulary.get(
                "context",
                [],
            )

            unknown = vocabulary.get(
                "unknown",
                [],
            )

            semantic_scene = {
                "objects": all_detections,

                "stuff": [
                    {
                        "label": str(x),
                        "source": "RAM++",
                        "semantic_type": "stuff",
                    }
                    for x in stuff
                ],

                "attributes": [
                    str(x)
                    for x in attributes
                ],

                "actions": [
                    str(x)
                    for x in actions
                ],

                "context": [
                    str(x)
                    for x in context
                ],

                "unknown": [
                    str(x)
                    for x in unknown
                ],

                # Store the actual RAM++ output as part of
                # the current scene result.
                "ram_tags": list(
                    self.current_ram_tags
                ),

                "semantic_vocabulary": vocabulary,
            }

            # -------------------------------------------------
            # Logging
            # -------------------------------------------------

            print()
            print("=" * 70)
            print("SEMANTIC POST-PROCESSING")
            print("=" * 70)

            print(
                f"Raw detections: "
                f"{before}"
            )

            print(
                f"After same-label deduplication: "
                f"{after_same_label}"
            )

            print(
                f"Final semantic objects: "
                f"{after_semantic}"
            )

            print()
            print("Objects:")

            for obj in all_detections:

                print(
                    f" - {obj['object_id']} | "
                    f"{obj['semantic_label']} | "
                    f"{obj['confidence']:.4f} | "
                    f"{obj['bbox']}"
                )

            print()
            print("Scene stuff:")

            for item in stuff:
                print(
                    f" - {item}"
                )

            return semantic_scene

        finally:
            # -------------------------------------------------
            # Always release model memory
            # -------------------------------------------------

            self.unload()

    # ---------------------------------------------------------
    # Unload
    # ---------------------------------------------------------

    def unload(self):

        try:
            self.detector.unload()
        except Exception as exc:
            print(
                f"Grounding DINO unload warning: {exc}"
            )

        try:
            self.ram_tagger.unload()
        except Exception as exc:
            print(
                f"RAM++ unload warning: {exc}"
            )

        self.current_vocabulary = None
        self.current_ram_tags = []