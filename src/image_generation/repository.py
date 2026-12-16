# repository.py
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

from .models import GenerationJob, GenerationRequest, GenerationMetadata, JobStatus


class JobRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS generation_jobs (
                id TEXT PRIMARY KEY, status TEXT NOT NULL, progress INTEGER NOT NULL,
                request_json TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                metadata_json TEXT, image_url TEXT, error TEXT)""")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.database_path, timeout=10)

    def create(self, job: GenerationJob) -> None:
        with self._connect() as conn:
            conn.execute("INSERT INTO generation_jobs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (
                str(job.id), job.status.value, job.progress, job.request.model_dump_json(),
                job.created_at.isoformat(), job.updated_at.isoformat(), None, None, None))

    def get(self, job_id: UUID) -> GenerationJob | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM generation_jobs WHERE id = ?", (str(job_id),)).fetchone()
        if row is None:
            return None
        return GenerationJob(id=UUID(row[0]), status=JobStatus(row[1]), progress=row[2],
            request=GenerationRequest.model_validate_json(row[3]), created_at=datetime.fromisoformat(row[4]),
            updated_at=datetime.fromisoformat(row[5]), metadata=GenerationMetadata.model_validate_json(row[6]) if row[6] else None,
            image_url=row[7], error=row[8])

    def update(self, job_id: UUID, *, status: JobStatus, progress: int, metadata: GenerationMetadata | None = None,
               image_url: str | None = None, error: str | None = None) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute("""UPDATE generation_jobs SET status=?, progress=?, updated_at=?, metadata_json=COALESCE(?, metadata_json),
                image_url=COALESCE(?, image_url), error=COALESCE(?, error) WHERE id=?""",
                (status.value, progress, now, metadata.model_dump_json() if metadata else None, image_url, error, str(job_id)))
