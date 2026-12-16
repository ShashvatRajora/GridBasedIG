import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from ram.models import ram_plus
from ram import inference_ram as inference
from ram import get_transform


IMAGE_SIZE = 384


def load_model(
    checkpoint: Path,
):

    device = (
        torch.device("cuda")
        if torch.cuda.is_available()
        else torch.device("cpu")
    )

    if device.type != "cuda":
        raise RuntimeError(
            "RAM++ requires CUDA in this project."
        )

    print("=" * 60)
    print("RAM++ WORKER")
    print("=" * 60)

    print(
        f"Checkpoint: {checkpoint}"
    )

    print(
        f"Device: {device}"
    )

    processor = get_transform(
        image_size=IMAGE_SIZE
    )

    model = ram_plus(
        pretrained=str(
            checkpoint
        ),
        image_size=IMAGE_SIZE,
        vit="swin_l",
    )

    model.eval()

    model = model.to(
        device
    )

    print(
        "RAM++ loaded."
    )

    return (
        model,
        processor,
        device,
    )


def run(
    image_path: Path,
    output_path: Path,
):

    project_dir = (
        Path(__file__).resolve().parents[2]
    )

    checkpoint = (
        project_dir
        / "models"
        / "ram"
        / "ram_plus_swin_large_14m.pth"
    )

    if not checkpoint.exists():
        raise FileNotFoundError(
            f"RAM++ checkpoint not found:\n"
            f"{checkpoint}"
        )

    # --------------------------------------------------
    # Load model
    # --------------------------------------------------

    model, processor, device = load_model(
        checkpoint
    )

    # --------------------------------------------------
    # Load image
    # --------------------------------------------------

    image = Image.open(
        image_path
    ).convert("RGB")

    tensor = (
        processor(image)
        .unsqueeze(0)
        .to(device)
    )

    # --------------------------------------------------
    # Inference
    # --------------------------------------------------

    print()
    print(
        "Running RAM++ inference..."
    )

    with torch.inference_mode():

        result = inference(
            tensor,
            model,
        )

    english_tags = result[0]

    tags = [
        tag.strip()
        for tag in english_tags.split("|")
        if tag.strip()
    ]

    tags = list(
        dict.fromkeys(tags)
    )

    print()
    print(
        "Image Tags:"
    )

    for tag in tags:
        print(
            f" - {tag}"
        )

    # --------------------------------------------------
    # Save result
    # --------------------------------------------------

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_data = {
        "tags": tags,
        "checkpoint": str(
            checkpoint
        ),
        "image": str(
            image_path
        ),
    }

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result_data,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print(
        f"RAM++ result saved to:"
    )

    print(
        output_path
    )

    # --------------------------------------------------
    # Cleanup
    # --------------------------------------------------

    del tensor
    del model
    del processor

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def main():

    parser = argparse.ArgumentParser(
        description="RAM++ isolated inference worker"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Input image path",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Output JSON path",
    )

    args = parser.parse_args()

    run(
        image_path=Path(
            args.image
        ),
        output_path=Path(
            args.output
        ),
    )


if __name__ == "__main__":
    main()