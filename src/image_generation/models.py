#models.py
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    REJECTED = "rejected"


class GenerationRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=2_000)
    style: str | None = Field(default=None, max_length=200)
    aspect_ratio: Literal["1:1", "4:3", "3:4", "16:9", "9:16"] = "1:1"
    seed: int | None = Field(default=None, ge=0, le=4_294_967_295)
    reference_image_url: str | None = Field(default=None, max_length=2_048)
    provider: str | None = Field(default=None, max_length=64)

    @field_validator("prompt")
    @classmethod
    def strip_prompt(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("prompt cannot be blank")
        return value


class GenerationMetadata(BaseModel):
    provider: str
    model: str
    seed: int
    resolved_prompt: str
    style: str | None
    aspect_ratio: str
    width: int
    height: int
    created_at: datetime


class GenerationJob(BaseModel):
    id: UUID
    status: JobStatus
    progress: int = Field(ge=0, le=100)
    request: GenerationRequest
    created_at: datetime
    updated_at: datetime
    metadata: GenerationMetadata | None = None
    image_url: str | None = None
    error: str | None = None


class ProviderResult(BaseModel):
    image_path: str
    metadata: GenerationMetadata
