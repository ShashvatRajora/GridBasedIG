"""Compatibility import for the application's single FastAPI entry point."""

from src.api.main import app

__all__ = ["app"]
