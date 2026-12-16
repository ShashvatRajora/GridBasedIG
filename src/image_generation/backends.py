"""Shared image-generation adapter contract and the local Diffusers adapter."""

from typing import Protocol

from PIL import Image

from .model_manager import ModelManager


class ImageBackend(Protocol):
    def generate(self, prompt: str, model: str, **settings) -> Image.Image:
        """Return a PIL image; never persist credentials in the job request."""


class LocalDiffusersBackend:
    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager

    def generate(self, prompt: str, model: str, **settings) -> Image.Image:
        return self.model_manager.generate(prompt=prompt, **settings)
