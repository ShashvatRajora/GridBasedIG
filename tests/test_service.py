from src.image_generation.model_manager import ModelManager
from src.image_generation.service import ImageGenerationService


PROMPT = (
    "A realistic picnic scene in a green park, "
        "with a picnic blanket, a wooden basket, three red apples, "
        "a ceramic cup, trees in the background, natural daylight, "
        "photorealistic"
)


def main():
    manager = ModelManager()

    try:
        manager.load()

        service = ImageGenerationService(manager)

        result = service.generate(
            prompt=PROMPT,
        )

        print()
        print("SERVICE TEST PASSED")
        print(result)

    finally:
        manager.unload()


if __name__ == "__main__":
    main()