import json
import tempfile
import unittest
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.generation_jobs import GenerationJobs
from src.api.routes import create_router


class FakeService:
    def __init__(self, storage_dir):
        self.storage_dir = Path(storage_dir)
        self.model_manager = type("Manager", (), {"loaded": True})()
        self.hosted_backend = type("Hosted", (), {
            "configured": True,
            "validate_model": lambda self, model: {"valid": True, "model": model},
        })()

    def generate(self, **request):
        image = self.storage_dir / f"parent_{request['job_id']}.png"
        metadata = image.with_suffix(".json")
        image.write_bytes(b"image")
        metadata.write_text(json.dumps({"job_id": request["job_id"], "image_file": str(image)}), encoding="utf-8")
        return {"job_id": request["job_id"], "image_path": str(image), "metadata_path": str(metadata), "generation_time_seconds": 72.72}


class JobAccessTests(unittest.TestCase):
    def test_hosted_choice_validates_then_queues_without_key_in_sqlite(self):
        with tempfile.TemporaryDirectory() as directory:
            service = FakeService(directory)
            jobs = GenerationJobs(service, Path(directory) / "jobs.sqlite3")
            app = FastAPI()
            app.include_router(create_router(jobs))
            key = (Path(directory) / ".module1_api_key").read_text(encoding="utf-8")
            headers = {"Authorization": f"Bearer {key}"}
            jobs.start()
            try:
                with TestClient(app) as client:
                    self.assertTrue(client.get("/api/v1/images/providers", headers=headers).json()["openrouter"]["configured"])
                    checked = client.get("/api/v1/images/providers/openrouter/check?model=example/image-model", headers=headers)
                    self.assertEqual(checked.status_code, 200)
                    rejected = client.post("/api/v1/images/generate", headers=headers, json={
                        "provider": "openrouter", "model": "example/image-model", "prompt": "An apple", "steps": 4,
                    })
                    self.assertEqual(rejected.status_code, 422)
                    self.assertEqual(jobs.list_jobs()["total"], 0)
                    response = client.post("/api/v1/images/generate", headers=headers, json={
                        "provider": "openrouter", "model": "example/image-model", "prompt": "An apple",
                    })
                    self.assertEqual(response.status_code, 202)
                    jobs.pending.join()
                    job = jobs.get(response.json()["job_id"])
                    self.assertEqual(job["request"], {"prompt": "An apple", "provider": "openrouter", "model": "example/image-model"})
                    self.assertNotIn("key", json.dumps(job).lower())
            finally:
                jobs.stop()

    def test_authenticated_deletion_removes_job_and_files(self):
        with tempfile.TemporaryDirectory() as directory:
            service = FakeService(directory)
            jobs = GenerationJobs(service, Path(directory) / "jobs.sqlite3")
            app = FastAPI()
            app.include_router(create_router(jobs))
            schema = app.openapi()["paths"]
            self.assertEqual(schema["/api/v1/images/generate"]["post"]["tags"], ["Image Generation"])
            self.assertEqual(schema["/api/v1/images/jobs"]["get"]["tags"], ["DB Traversal"])
            self.assertEqual(schema["/api/v1/images/jobs/{job_id}"]["delete"]["tags"], ["DB Traversal"])
            self.assertIn("background", schema["/api/v1/images/generate"]["post"]["description"])
            self.assertIn("metadata matches", schema["/api/v1/images/jobs/{job_id}/image"]["get"]["description"])
            key = (Path(directory) / ".module1_api_key").read_text(encoding="utf-8")
            with TestClient(app) as client:
                self.assertEqual(client.post("/api/v1/images/generate", json={"prompt": "an apple"}).status_code, 401)
                self.assertEqual(client.get("/api/v1/images/jobs").status_code, 401)
                jobs.start()
                headers = {"Authorization": f"Bearer {key}"}
                response = client.post("/api/v1/images/generate", json={"prompt": "an apple"}, headers=headers)
                self.assertEqual(response.status_code, 202)
                job_id = response.json()["job_id"]
                self.assertEqual(response.json()["status_url"], f"/api/v1/images/jobs/{job_id}")
                jobs.pending.join()
                completed = client.get(f"/api/v1/images/jobs/{job_id}", headers=headers).json()
                self.assertIn("Image generation completed in 72.72 seconds", completed["message"])
                self.assertEqual(completed["image_url"], f"/api/v1/images/jobs/{job_id}/image")
                listing = client.get("/api/v1/images/jobs", headers=headers)
                self.assertEqual(listing.status_code, 200)
                self.assertEqual(listing.json()["total"], 1)
                self.assertEqual(listing.json()["jobs"][0]["job_id"], job_id)
                self.assertEqual(listing.json()["jobs"][0]["image_url"], f"/api/v1/images/jobs/{job_id}/image")
                self.assertTrue(listing.json()["jobs"][0]["image_available"])
                self.assertNotIn("request", listing.json()["jobs"][0])
                self.assertEqual(client.get("/api/v1/images/jobs?limit=0", headers=headers).status_code, 422)
                self.assertEqual(client.get("/api/v1/images/jobs?offset=1", headers=headers).json()["jobs"], [])
                self.assertEqual(client.get(f"/api/v1/images/jobs/{job_id}/image", headers=headers).content, b"image")
                # A successful row must never serve another job's image.
                metadata_path = Path(directory) / f"parent_{job_id}.json"
                original_metadata = metadata_path.read_text(encoding="utf-8")
                metadata_path.write_text('{"job_id":"another-job"}', encoding="utf-8")
                unavailable = client.get(f"/api/v1/images/jobs/{job_id}/image", headers=headers)
                self.assertEqual(unavailable.status_code, 404)
                self.assertIn("does not match", unavailable.json()["detail"])
                self.assertFalse(client.get("/api/v1/images/jobs", headers=headers).json()["jobs"][0]["image_available"])
                metadata_path.write_text(original_metadata, encoding="utf-8")
                (Path(directory) / f"parent_{job_id}.png").unlink()
                missing = client.get(f"/api/v1/images/jobs/{job_id}/image", headers=headers)
                self.assertEqual(missing.status_code, 404)
                self.assertIn("does not exist", missing.json()["detail"])
                self.assertIsNone(client.get("/api/v1/images/jobs", headers=headers).json()["jobs"][0]["image_url"])
                self.assertEqual(client.get(f"/api/v1/images/jobs/{job_id}").status_code, 401)
                self.assertEqual(client.get(f"/api/v1/images/jobs/{job_id}/image").status_code, 401)
                self.assertEqual(client.delete(f"/api/v1/images/jobs/{job_id}").status_code, 401)
                self.assertEqual(client.delete(f"/api/v1/images/jobs/{job_id}", headers=headers).status_code, 204)
                self.assertFalse((Path(directory) / f"parent_{job_id}.png").exists())
                self.assertFalse((Path(directory) / f"parent_{job_id}.json").exists())
                self.assertEqual(client.get(f"/api/v1/images/jobs/{job_id}", headers=headers).status_code, 404)
                self.assertEqual(client.get(f"/api/v1/images/jobs/{job_id}/image", headers=headers).status_code, 404)
                self.assertEqual(client.get("/api/v1/images/jobs", headers=headers).json()["total"], 0)
                jobs.stop()


if __name__ == "__main__":
    unittest.main()
