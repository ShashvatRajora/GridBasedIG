import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from src.image_generation import model_manager


class LocalModelSourceTests(unittest.TestCase):
    def test_absolute_diffusers_directory_is_passed_to_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            source = str(Path(directory).resolve())
            pipe = Mock()
            with patch.object(model_manager, "LOCAL_MODEL_SOURCE", source), \
                    patch.object(model_manager, "LOCAL_MODEL_PATH", source), \
                    patch.object(model_manager, "MODEL_REVISION", "remote-only-revision"), \
                    patch.object(model_manager.DiffusionPipeline, "from_pretrained", return_value=pipe) as load:
                manager = model_manager.ModelManager()
                manager.load()
                load.assert_called_once_with(source, dtype=model_manager.TORCH_DTYPE)
                self.assertTrue(manager.loaded)


if __name__ == "__main__":
    unittest.main()
