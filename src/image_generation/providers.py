#providers.py
from __future__ import annotations

import hashlib
import html
from abc import ABC, abstractmethod
from pathlib import Path
from uuid import UUID

from .models import GenerationMetadata, GenerationRequest, ProviderResult


ASPECT_SIZES = {
    "1:1": (1024, 1024), "4:3": (1024, 768), "3:4": (768, 1024),
    "16:9": (1280, 720), "9:16": (720, 1280),
}


class ImageProvider(ABC):
    """Adapter contract for local or hosted text-to-image models."""

    name: str

    @abstractmethod
    def generate(self, request: GenerationRequest, job_id: UUID, output_dir: Path) -> ProviderResult:
        raise NotImplementedError


class DeterministicMockProvider(ImageProvider):
    """Development provider that creates a deterministic SVG image without network access."""

    name = "mock"

    def generate(self, request: GenerationRequest, job_id: UUID, output_dir: Path) -> ProviderResult:
        width, height = ASPECT_SIZES[request.aspect_ratio]
        seed = request.seed if request.seed is not None else int(hashlib.sha256(request.prompt.encode()).hexdigest()[:8], 16)
        accent = f"#{seed & 0xFFFFFF:06x}"
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{job_id}.svg"
        image_path = output_dir / filename
        safe_prompt = html.escape(request.prompt)
        safe_style = html.escape(request.style or "default")
        image_path.write_text(
            f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<defs><linearGradient id="g" x1="0" x2="1" y1="0" y2="1"><stop stop-color="#171923"/><stop offset="1" stop-color="{accent}"/></linearGradient></defs>
<rect width="100%" height="100%" fill="url(#g)"/><circle cx="{width // 2}" cy="{height // 2}" r="{min(width, height) // 4}" fill="none" stroke="white" stroke-opacity=".45" stroke-width="8"/>
<text x="50%" y="46%" text-anchor="middle" fill="white" font-family="sans-serif" font-size="36">Mock generation</text>
<text x="50%" y="53%" text-anchor="middle" fill="white" fill-opacity=".82" font-family="sans-serif" font-size="22">{safe_prompt[:120]}</text>
<text x="50%" y="60%" text-anchor="middle" fill="white" fill-opacity=".65" font-family="sans-serif" font-size="18">style: {safe_style} · seed: {seed}</text></svg>''',
            encoding="utf-8",
        )
        from datetime import datetime, timezone
        return ProviderResult(
            image_path=filename,
            metadata=GenerationMetadata(provider=self.name, model="deterministic-svg-v1", seed=seed,
                resolved_prompt=request.prompt, style=request.style, aspect_ratio=request.aspect_ratio,
                width=width, height=height, created_at=datetime.now(timezone.utc)),
        )


class ProviderRegistry:
    def __init__(self) -> None:
        self._providers: dict[str, ImageProvider] = {"mock": DeterministicMockProvider()}

    def get(self, name: str) -> ImageProvider:
        try:
            return self._providers[name]
        except KeyError as exc:
            raise ValueError(f"Unknown image provider: {name}") from exc

    def register(self, provider: ImageProvider) -> None:
        self._providers[provider.name] = provider
