"""Optional OpenRouter text-to-image adapter. Credentials never enter job records."""

import base64
import binascii
import io
import os

import httpx
from PIL import Image, UnidentifiedImageError


class OpenRouterBackend:
    BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(self, api_key: str | None = None, client: httpx.Client | None = None):
        self.api_key = api_key if api_key is not None else os.getenv("OPENROUTER_API_KEY", "")
        self.client = client

    @property
    def configured(self) -> bool:
        return bool(self.api_key.strip())

    def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        if not self.configured:
            raise ValueError("OPENROUTER_API_KEY is not configured")
        headers = {"Authorization": f"Bearer {self.api_key}"}
        client = self.client or httpx.Client(timeout=180)
        try:
            response = client.request(method, self.BASE_URL + path, headers=headers, **kwargs)
            if response.status_code >= 400:
                # Avoid reflecting provider response bodies: they can contain private data.
                raise ValueError(f"OpenRouter request failed (HTTP {response.status_code})")
            return response
        except httpx.RequestError as exc:
            raise RuntimeError("OpenRouter is temporarily unreachable") from exc
        finally:
            if self.client is None:
                client.close()

    def validate_model(self, model: str) -> dict:
        """Check the key and image catalog without making a billable image request."""
        self._request("GET", "/key")
        catalog = self._request("GET", "/images/models").json()
        models = catalog.get("data", [])
        if not any(isinstance(item, dict) and item.get("id") == model for item in models):
            raise ValueError("Selected model is not in OpenRouter's image generation catalog")
        return {"provider": "openrouter", "valid": True, "model": model, "image_model_available": True}

    def generate(self, prompt: str, model: str) -> Image.Image:
        """Request one image; provider-specific controls are intentionally omitted."""
        response = self._request("POST", "/images", json={"model": model, "prompt": prompt})
        try:
            payload = response.json()
            item = payload["data"][0]
            encoded = item["b64_json"]
            if not isinstance(encoded, str) or len(encoded) > 80_000_000:
                raise ValueError("Invalid image response")
            raw = base64.b64decode(encoded, validate=True)
            with Image.open(io.BytesIO(raw)) as decoded:
                decoded.load()
                return decoded.convert("RGB")
        except (KeyError, IndexError, TypeError, ValueError, binascii.Error, UnidentifiedImageError, OSError) as exc:
            raise RuntimeError("OpenRouter did not return a readable image") from exc
