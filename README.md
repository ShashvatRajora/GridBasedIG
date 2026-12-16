# GridBasedIG

Local parent-image generation with FLUX.2 Klein 4B. Use the existing `GridBasedIGVenv` environment and `.env` configuration on D:.

## Project modules

See [the module map](docs/MODULES.md) for the files owned by each module and the shared API. Module 1 is the **parent image generation** component in `src/image_generation/`, with its HTTP job endpoints in `src/api/`. [Its interactive call graph](docs/module1_call_graph.html) traces the current runtime. Scene analysis in `src/scene_analysis/` is separate work; generating a parent image does not run it automatically.

## Start the API

```powershell
& .\GridBasedIGVenv\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Use **one API process**. The GPU worker serializes requests within that process; multiple Uvicorn workers would each load a model and create their own GPU worker.

The local API accepts width and height in multiples of 16 from 256 through 512, and 1 through 8 inference steps. These conservative bounds reflect the verified 8 GB GPU setup. Restart the API after editing code. `requirements.txt` records the tested direct dependency versions; the existing environment uses the CUDA 12.9 build of PyTorch (`2.8.0+cu129`). When recreating the environment, install the matching CUDA wheel through PyTorch's CUDA index rather than a CPU-only build.

`src.image_generation.api:app` is a compatibility import for the same application. `/docs` provides the interactive API reference.

## Access and deletion in Swagger

All `/api/v1/images` operations require the local bearer key. The API creates it once at `storage/.module1_api_key`. In PowerShell, read your key locally with `Get-Content .\storage\.module1_api_key`; do not share it or commit it. In `/docs`, click **Authorize**, paste the key into the HTTP Bearer field, and authorize. The key also works for jobs created before this change. This is one key for this local API, not separate user accounts; anyone who has it can access any job. People with direct access to the `storage/` directory can read its files independently of the API.

## Generate and retrieve an image

1. In Swagger's **Image Generation** section, call `POST /api/v1/images/generate` with JSON such as `{"prompt":"Three red apples on a table","width":512,"height":512,"steps":4,"seed":42}`. The HTTP 202 response includes a `job_id`, a status link, and a message saying the job is queued or running.
2. In Swagger's **DB Traversal** section, use `GET /api/v1/images/jobs` to list existing IDs (newest first, with `limit` and `offset` pagination). `image_available` is true only when the PNG and matching job metadata both exist; missing images have `image_url: null`, even when the database status is `succeeded`. Poll `GET /api/v1/images/jobs/{job_id}` for full details and `queued`, `running`, `succeeded`, or `failed` status. On success, its message reports the generation time and the image's availability. The POST response cannot update after returning 202, so check the GET response for completion.
3. On success, fetch `GET /api/v1/images/jobs/{job_id}/image`. The PNG and metadata JSON are also saved in `storage/`.
4. To remove a job and its PNG and metadata JSON, call `DELETE /api/v1/images/jobs/{job_id}` in Swagger. A running job returns 409; wait for it to finish. A queued job can be removed before its turn. A successful deletion returns 204; subsequent lookups return 404.

Jobs are recorded in `storage/generation_jobs.sqlite3`. A queued job survives an API restart; an interrupted running job is queued again. Progress currently reports queue/start/completion milestones, not individual FLUX inference steps.

The API job ID is used in the PNG/JSON metadata and result. `model_revision` is null unless `MODEL_REVISION` is set in `.env`, in which case that revision is also passed to the model loader.

