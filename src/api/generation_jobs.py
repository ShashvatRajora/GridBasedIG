"""One-worker, SQLite-backed queue for local GPU generation."""

import json
import queue
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from src.image_generation.service import ImageGenerationService


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class GenerationJobs:
    def __init__(self, service: ImageGenerationService, database: Path):
        self.service = service
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self.pending: queue.Queue[str | None] = queue.Queue()
        self.worker: threading.Thread | None = None
        self._lock = threading.Lock()
        self._stopping = False
        with self._connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, status TEXT NOT NULL, progress INTEGER NOT NULL,
                request_json TEXT NOT NULL, result_json TEXT, error TEXT,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""")

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.database, timeout=30)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # Restores queued jobs, requeues jobs interrupted by a restart, and starts the worker thread.
    def start(self):
        with self._lock:
            if self.worker is not None and self.worker.is_alive():
                return
            self._stopping = False
            with self._connect() as conn:
                conn.execute("UPDATE jobs SET status='queued', progress=0, updated_at=? WHERE status='running'", (utc_now(),))
                queued = conn.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY created_at").fetchall()
            for (job_id,) in queued:
                self.pending.put(job_id)
            self.worker = threading.Thread(target=self._run, name="image-generation-worker", daemon=True)
            self.worker.start()

    def stop(self):
        with self._lock:
            self._stopping = True
        if self.worker is not None and self.worker.is_alive():
            self.pending.put(None)
            self.worker.join()
            
            
    # Creates a job ID, saves the request as queued, and puts its ID in the worker queue.
    def submit(self, request: dict) -> dict:
        with self._lock:
            if self._stopping or self.worker is None or not self.worker.is_alive():
                raise RuntimeError("Generation worker is not running")
            job_id = str(uuid4())
            now = utc_now()
            with self._connect() as conn:
                conn.execute("INSERT INTO jobs VALUES (?, 'queued', 0, ?, NULL, NULL, ?, ?)",
                             (job_id, json.dumps(request), now, now))
            self.pending.put(job_id)
        return self.get(job_id)
    
    
    # Reads a job's status, request, result, and error.
    def get(self, job_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT id, status, progress, request_json, result_json, error, created_at, updated_at FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            return None
        return {"job_id": row[0], "status": row[1], "progress": row[2],
                "request": json.loads(row[3]), "result": json.loads(row[4]) if row[4] else None,
                "error": row[5], "created_at": row[6], "updated_at": row[7]}

    def image_for_job(self, job: dict) -> tuple[Path | None, str | None]:
        """Verify the image and metadata belong to this exact SQLite job."""
        if job["status"] != "succeeded" or not job.get("result"):
            return None, "Image generation has not succeeded"
        result = job["result"]
        if not isinstance(result, dict) or not all(result.get(key) for key in ("image_path", "metadata_path")):
            return None, "Image file for this job does not exist"
        storage = self.service.storage_dir.resolve()
        image_path = Path(result["image_path"]).resolve()
        metadata_path = Path(result["metadata_path"]).resolve()
        if (image_path.parent != storage or metadata_path.parent != storage
                or image_path.suffix != ".png" or metadata_path.suffix != ".json"
                or image_path.stem != metadata_path.stem):
            return None, "Saved image paths are invalid for this job"
        if not image_path.is_file() or not metadata_path.is_file():
            return None, "Image file or metadata for this job does not exist"
        try:
            with metadata_path.open(encoding="utf-8") as file:
                metadata = json.load(file)
        except (OSError, ValueError):
            return None, "Image metadata for this job cannot be read"
        if (metadata.get("job_id") != job["job_id"]
                or not isinstance(metadata.get("image_file"), str)
                or Path(metadata["image_file"]).resolve() != image_path):
            return None, "Image metadata does not match this job ID"
        return image_path, None

    def list_jobs(self, limit: int = 20, offset: int = 0) -> dict:
        """Return a bounded, newest-first overview without loading stored prompts."""
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
            rows = conn.execute(
                "SELECT id, status, progress, created_at, updated_at, result_json "
                "FROM jobs ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "jobs": [self._job_summary(row) for row in rows],
        }

    def _job_summary(self, row: tuple) -> dict:
        job = {"job_id": row[0], "status": row[1],
               "result": json.loads(row[5]) if row[5] else None}
        image_path, _ = self.image_for_job(job)
        return {
            "job_id": row[0], "status": row[1], "progress": row[2],
            "created_at": row[3], "updated_at": row[4],
            "image_available": image_path is not None,
            "image_url": f"/api/v1/images/jobs/{row[0]}/image" if image_path else None,
        }


    # Removes a queued or finished job and its verified PNG/metadata paths.
    def delete(self, job_id: str) -> bool:
        """Remove a queued or completed job and only its verified output files."""
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT status, result_json FROM jobs WHERE id=?", (job_id,)
                ).fetchone()
                if row is None:
                    return False
                if row[0] == "running":
                    raise RuntimeError("A running job cannot be deleted; wait for it to finish")
                if row[1]:
                    result = json.loads(row[1])
                    storage = self.service.storage_dir.resolve()
                    paths = [Path(result[name]).resolve() for name in ("image_path", "metadata_path")]
                    image_path, metadata_path = paths
                    if (any(path.parent != storage for path in paths)
                            or image_path.suffix != ".png" or metadata_path.suffix != ".json"
                            or image_path.stem != metadata_path.stem
                            or not image_path.stem.startswith("parent_")):
                        raise RuntimeError("Job output paths are invalid; files were not deleted")
                    for path in paths:
                        path.unlink(missing_ok=True)
                conn.execute("DELETE FROM jobs WHERE id=?", (job_id,))
        return True


    # Records status changes such as running, succeeded, or failed.        
    def _update(self, job_id: str, status: str, progress: int, result=None, error=None):
        with self._connect() as conn:
            conn.execute("UPDATE jobs SET status=?, progress=?, result_json=?, error=?, updated_at=? WHERE id=?",
                         (status, progress, json.dumps(result) if result else None, error, utc_now(), job_id))

    def _run(self):
        while True:
            job_id = self.pending.get()
            try:
                if job_id is None:
                    return
                if self._stopping:
                    # Queued jobs remain in SQLite for the next process start.
                    continue
                with self._lock:
                    job = self.get(job_id)
                    if job is None or job["status"] != "queued":
                        continue
                    self._update(job_id, "running", 10)
                try:
                    result = self.service.generate(job_id=job_id, **job["request"])
                    self._update(job_id, "succeeded", 100, result=result)
                except Exception as exc:
                    self._update(job_id, "failed", 100, error=str(exc))
            finally:
                self.pending.task_done()
