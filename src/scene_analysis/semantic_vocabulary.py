from dataclasses import dataclass
from typing import Dict, List


@dataclass
class SemanticVocabulary:
    things: List[str]
    stuff: List[str]
    attributes: List[str]
    actions: List[str]
    context: List[str]
    unknown: List[str]
    aliases: Dict[str, str]

    def to_dict(self):
        return {
            "things": self.things,
            "stuff": self.stuff,
            "attributes": self.attributes,
            "actions": self.actions,
            "context": self.context,
            "unknown": self.unknown,
            "aliases": self.aliases,
        }

    @property
    def grounding_candidates(self) -> List[str]:
        """
        Concepts that are worth sending to Grounding DINO.

        We intentionally exclude:
        - attributes
        - actions
        - scene/context concepts
        """

        return list(dict.fromkeys(
            self.things +
            self.stuff +
            self.unknown
        ))


class SemanticVocabularyBuilder:

    # ========================================================
    # ALIASES
    # ========================================================

    ALIASES = {
        # Cups
        "coffee cup": "cup",
        "coffee mug": "cup",
        "mug": "cup",

        # Baskets
        "picnic basket": "basket",

        # Table covering
        "table cloth": "tablecloth",

        # Plurals
        "apples": "apple",
        "baskets": "basket",
        "cups": "cup",
        "mugs": "cup",
        "trees": "tree",
        "blankets": "blanket",
        "cloths": "cloth",
    }

    # ========================================================
    # ATTRIBUTES
    # ========================================================

    ATTRIBUTE_TAGS = {
        # Colors
        "red",
        "green",
        "blue",
        "yellow",
        "orange",
        "purple",
        "pink",
        "black",
        "white",
        "gray",
        "grey",
        "brown",

        # Size
        "large",
        "small",
        "tiny",
        "big",

        # Appearance
        "lush",
        "bright",
        "dark",
        "light",

        # Materials / properties
        "wooden",
        "metal",
        "plastic",
        "ceramic",
    }

    # ========================================================
    # ACTIONS
    # ========================================================

    ACTION_TAGS = {
        "sit",
        "sitting",
        "stand",
        "standing",
        "walk",
        "walking",
        "run",
        "running",
        "jump",
        "jumping",
        "lay",
        "lying",
        "sleep",
        "sleeping",
        "eat",
        "eating",
        "drink",
        "drinking",
    }

    # ========================================================
    # SCENE / CONTEXT
    # ========================================================

    CONTEXT_TAGS = {
        "park",
        "picnic",
        "outdoor",
        "outdoors",
        "indoor",
        "indoors",
        "landscape",
        "scenery",
        "background",
        "room",
        "home",
        "kitchen",
        "street",
        "beach",
        "forest",
        "garden",
        "city",
        "office",
    }

    # ========================================================
    # STUFF
    #
    # "Stuff" represents regions that are spatially meaningful
    # but usually do not behave like individual countable
    # objects.
    # ========================================================

    STUFF_TAGS = {
        "grass",
        "water",
        "sky",
        "sand",
        "snow",
        "ground",
        "soil",
        "mud",
        "smoke",
        "fog",
        "cloud",
        "clouds",
        "tablecloth",
        "blanket",
        "cloth",
        "fabric",
        "foliage",
        "vegetation",
        "vegetation",
    }

    # ========================================================
    # THINGS
    #
    # Common discrete objects. This is only a prior; unknown
    # nouns are still preserved rather than discarded.
    # ========================================================

    THING_TAGS = {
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

    # ========================================================
    # CANONICALIZATION
    # ========================================================

    def canonicalize(self, tag: str) -> str:

        tag = tag.strip().lower()

        if not tag:
            return ""

        # Direct alias
        if tag in self.ALIASES:
            return self.ALIASES[tag]

        # Basic plural normalization
        if tag.endswith("ies"):
            return tag[:-3] + "y"

        if tag.endswith("s") and not tag.endswith("ss"):
            return tag[:-1]

        return tag

    # ========================================================
    # CLASSIFICATION
    # ========================================================

    def classify(self, tag: str) -> str:

        canonical = self.canonicalize(tag)

        if not canonical:
            return "unknown"

        if canonical in self.ATTRIBUTE_TAGS:
            return "attribute"

        if canonical in self.ACTION_TAGS:
            return "action"

        if canonical in self.CONTEXT_TAGS:
            return "context"

        if canonical in self.STUFF_TAGS:
            return "stuff"

        if canonical in self.THING_TAGS:
            return "thing"

        # IMPORTANT:
        #
        # Unknown semantic nouns are NOT discarded.
        #
        # We preserve them and allow Grounding DINO to determine
        # whether they correspond to a real visual region.
        return "unknown"

    # ========================================================
    # BUILD VOCABULARY
    # ========================================================

    def build(self, tags: List[str]) -> SemanticVocabulary:

        things = []
        stuff = []
        attributes = []
        actions = []
        context = []
        unknown = []

        aliases = {}

        for raw_tag in tags:

            raw = raw_tag.strip().lower()

            if not raw:
                continue

            canonical = self.canonicalize(raw)

            if raw != canonical:
                aliases[raw] = canonical

            category = self.classify(canonical)

            if category == "thing":

                if canonical not in things:
                    things.append(canonical)

            elif category == "stuff":

                if canonical not in stuff:
                    stuff.append(canonical)

            elif category == "attribute":

                if canonical not in attributes:
                    attributes.append(canonical)

            elif category == "action":

                if canonical not in actions:
                    actions.append(canonical)

            elif category == "context":

                if canonical not in context:
                    context.append(canonical)

            else:

                if canonical not in unknown:
                    unknown.append(canonical)

        return SemanticVocabulary(
            things=things,
            stuff=stuff,
            attributes=attributes,
            actions=actions,
            context=context,
            unknown=unknown,
            aliases=aliases,
        )