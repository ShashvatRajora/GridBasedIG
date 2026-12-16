import tempfile
import unittest
from pathlib import Path
from threading import Lock
from time import sleep

from src.api.generation_jobs import GenerationJobs


class FakeGenerationService:
    def __init__(self, storage_dir=None):
        self.active = 0
        self.peak = 0
        self.lock = Lock()
        self.storage_dir = Path(storage_dir) if storage_dir else None

    def generate(self, **request):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        sleep(0.02)
        with self.lock:
            self.active -= 1
        return {"image_path": "example.png", "prompt": request["prompt"], "job_id": request["job_id"]}


class GenerationJobsTests(unittest.TestCase):
    def test_jobs_are_serial_and_persisted(self):
        with tempfile.TemporaryDirectory() as directory:
            service = FakeGenerationService()
            jobs = GenerationJobs(service, Path(directory) / "jobs.sqlite3")
            jobs.start()
            first = jobs.submit({"prompt": "first"})
            second = jobs.submit({"prompt": "second"})
            jobs.pending.join()
            self.assertEqual(service.peak, 1)
            self.assertEqual(jobs.get(first["job_id"])["status"], "succeeded")
            self.assertEqual(jobs.get(second["job_id"])["result"]["prompt"], "second")
            self.assertEqual(jobs.get(first["job_id"])["result"]["job_id"], first["job_id"])
            jobs.stop()
            reopened = GenerationJobs(service, Path(directory) / "jobs.sqlite3")
            self.assertEqual(reopened.get(first["job_id"])["status"], "succeeded")

    def test_delete_removes_only_its_files_and_row(self):
        with tempfile.TemporaryDirectory() as directory:
            storage = Path(directory)
            service = FakeGenerationService(storage)
            jobs = GenerationJobs(service, storage / "jobs.sqlite3")
            # Create a completed row and matching output pair without loading a model.
            jobs.start()
            job = jobs.submit({"prompt": "apple"})
            jobs.pending.join()
            image = storage / "parent_test.png"
            metadata = storage / "parent_test.json"
            other = storage / "parent_other.png"
            for path in (image, metadata, other):
                path.write_bytes(b"test")
            jobs._update(job["job_id"], "succeeded", 100,
                         result={"image_path": str(image), "metadata_path": str(metadata)})
            self.assertTrue(jobs.delete(job["job_id"]))
            self.assertIsNone(jobs.get(job["job_id"]))
            self.assertFalse(image.exists())
            self.assertFalse(metadata.exists())
            self.assertTrue(other.exists())
            jobs.stop()

    def test_delete_rejects_running_job(self):
        with tempfile.TemporaryDirectory() as directory:
            jobs = GenerationJobs(FakeGenerationService(directory), Path(directory) / "jobs.sqlite3")
            jobs.start()
            job = jobs.submit({"prompt": "apple"})
            jobs.pending.join()
            jobs._update(job["job_id"], "running", 10)
            with self.assertRaisesRegex(RuntimeError, "running job"):
                jobs.delete(job["job_id"])
            self.assertIsNotNone(jobs.get(job["job_id"]))
            jobs.stop()


if __name__ == "__main__":
    unittest.main()
