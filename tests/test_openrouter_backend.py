import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
from PIL import Image

from src.image_generation.openrouter_backend import OpenRouterBackend
from src.image_generation.service import ImageGenerationService


class OpenRouterTests(unittest.TestCase):
    def test_validation_and_generation_with_mock_http(self):
        png = io.BytesIO()
        Image.new("RGB", (640, 480), "blue").save(png, format="PNG")
        calls = []

        def respond(request):
            calls.append((request.method, request.url.path))
            self.assertEqual(request.headers["Authorization"], "Bearer test-secret")
            if request.url.path == "/api/v1/key":
                return httpx.Response(200, json={"data": {"label": "test"}})
            if request.url.path == "/api/v1/images/models":
                return httpx.Response(200, json={"data": [{"id": "example/image-model"}]})
            self.assertEqual(request.url.path, "/api/v1/images")
            self.assertEqual(json.loads(request.content), {"prompt": "An apple", "model": "example/image-model"})
            return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(png.getvalue()).decode()}]})

        with httpx.Client(transport=httpx.MockTransport(respond)) as client:
            backend = OpenRouterBackend(api_key="test-secret", client=client)
            self.assertTrue(backend.validate_model("example/image-model")["valid"])
            self.assertEqual(calls, [("GET", "/api/v1/key"), ("GET", "/api/v1/images/models")])
            with tempfile.TemporaryDirectory() as directory:
                manager = Mock()
                with patch("src.image_generation.service.STORAGE_DIR", directory):
                    service = ImageGenerationService(manager, backend)
                    result = service.generate(prompt="An apple", provider="openrouter", model="example/image-model", job_id="hosted-job")
                manager.generate.assert_not_called()
                metadata = json.loads(Path(result["metadata_path"]).read_text(encoding="utf-8"))
                self.assertEqual(metadata["provider"], "openrouter")
                self.assertEqual(metadata["model"], "example/image-model")
                self.assertEqual((metadata["width"], metadata["height"]), (640, 480))
                self.assertIsNone(metadata["seed"])
                self.assertNotIn("test-secret", json.dumps(metadata))
                with Image.open(result["image_path"]) as saved:
                    self.assertEqual(saved.size, (640, 480))

    def test_invalid_key_is_redacted(self):
        def deny(_):
            return httpx.Response(401, json={"error": "test-secret is invalid"})
        with httpx.Client(transport=httpx.MockTransport(deny)) as client:
            backend = OpenRouterBackend(api_key="test-secret", client=client)
            with self.assertRaisesRegex(ValueError, "HTTP 401") as caught:
                backend.validate_model("example/image-model")
            self.assertNotIn("test-secret", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
