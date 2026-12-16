import json
from pathlib import Path

from semantic_vocabulary import SemanticVocabularyBuilder


PROJECT_DIR = Path(__file__).resolve().parents[2]

RAM_TAG_FILE = (
    PROJECT_DIR
    / "storage"
    / "scene_analysis"
    / "ram_tags.json"
)


if not RAM_TAG_FILE.exists():
    raise FileNotFoundError(
        f"RAM tag file not found: {RAM_TAG_FILE}"
    )


with open(
    RAM_TAG_FILE,
    "r",
    encoding="utf-8"
) as f:
    data = json.load(f)


tags = data["tags"]

builder = SemanticVocabularyBuilder()

vocabulary = builder.build(tags)


print("=" * 70)
print("SEMANTIC VOCABULARY")
print("=" * 70)

print("\nTHINGS")
for item in vocabulary.things:
    print(" -", item)

print("\nSTUFF")
for item in vocabulary.stuff:
    print(" -", item)

print("\nATTRIBUTES")
for item in vocabulary.attributes:
    print(" -", item)

print("\nACTIONS")
for item in vocabulary.actions:
    print(" -", item)

print("\nCONTEXT")
for item in vocabulary.context:
    print(" -", item)

print("\nUNKNOWN")
for item in vocabulary.unknown:
    print(" -", item)

print("\nGROUNDING CANDIDATES")
for item in vocabulary.grounding_candidates:
    print(" -", item)

print("\nALIASES")
for source, target in vocabulary.aliases.items():
    print(f" - {source} -> {target}")


output_file = (
    PROJECT_DIR
    / "storage"
    / "scene_analysis"
    / "semantic_vocabulary.json"
)

with open(
    output_file,
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        vocabulary.to_dict(),
        f,
        indent=2
    )

print()
print(f"Saved: {output_file}")