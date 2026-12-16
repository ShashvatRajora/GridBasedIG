import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from src.image_generation.service import ImageGenerationService


class TestImageGenerationService(unittest.TestCase):
    def test_generation_persists_image_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            model_manager = Mock()
            model_manager.generate.return_value = Image.new("RGB", (256, 256), "white")

            with patch("src.image_generation.service.STORAGE_DIR", directory):
                service = ImageGenerationService(model_manager)
                result = service.generate(
                    prompt="Three red apples",
                    width=256,
                    height=256,
                    steps=1,
                    seed=7,
                    job_id="test-job-id",
                )

            image_path = Path(result["image_path"])
            metadata_path = Path(result["metadata_path"])
            self.assertTrue(image_path.is_file())
            self.assertTrue(metadata_path.is_file())
            with image_path.open("rb") as image_file:
                self.assertEqual(image_file.read(8), b"\x89PNG\r\n\x1a\n")
            with metadata_path.open(encoding="utf-8") as metadata_file:
                metadata = json.load(metadata_file)
            self.assertEqual(metadata["prompt"], "Three red apples")
            self.assertEqual(metadata["seed"], 7)
            self.assertEqual(metadata["job_id"], "test-job-id")
            self.assertEqual(result["job_id"], "test-job-id")
            self.assertEqual(metadata["precision"], "float16")

    def test_metadata_failure_removes_image_and_temporary_files(self):
        with tempfile.TemporaryDirectory() as directory:
            model_manager = Mock()
            model_manager.generate.return_value = Image.new("RGB", (256, 256), "white")
            with patch("src.image_generation.service.STORAGE_DIR", directory):
                service = ImageGenerationService(model_manager)
                with patch("src.image_generation.service.json.dump", side_effect=OSError("disk full")):
                    with self.assertRaisesRegex(OSError, "disk full"):
                        service.generate(prompt="A red apple", width=256, height=256)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_rejects_empty_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            model_manager = Mock()
            with patch("src.image_generation.service.STORAGE_DIR", directory):
                service = ImageGenerationService(model_manager)
                with self.assertRaisesRegex(ValueError, "Prompt cannot be empty"):
                    service.generate(prompt="  ")


if __name__ == "__main__":
    unittest.main()
