# Module 1: Parent image generation

Parent-image generation supports a configured local Diffusers model (FLUX.2 Klein 4B by default) and an optional OpenRouter image model. Use the existing `GridBasedIGVenv` environment and `.env` configuration on D:.

## Choose a generation source

- **Local (default):** Set `LOCAL_MODEL_ENABLED=true`. Use `MODEL_NAME` for a compatible Diffusers repository ID, or set `LOCAL_MODEL_PATH` to an absolute directory containing `model_index.json`. The path takes precedence. One compatible local model is loaded per process; other architectures may require their own adapter. Keep the conservative defaults for an 8 GB GPU.
- **OpenRouter:** set `OPENROUTER_API_KEY` in `.env`, restart the API, then use `GET /api/v1/images/providers/openrouter/check?model=...` to validate the key and image-capable model ID without generating. `GET /api/v1/images/providers` shows whether each source is configured. For an API-only machine without a CUDA GPU, set `LOCAL_MODEL_ENABLED=false` before starting. The key stays in `.env` and process memory; it is never submitted in the job body, stored in SQLite, or written to image metadata. OpenRouter image generation consumes credits; validation does not create an image.

Example local request (existing clients can omit `provider`):

```json
{"provider":"local","prompt":"Three red apples on a table","width":512,"height":512,"steps":4,"seed":42}
```

Your current FLUX download is under `D:\GridBasedIG\hf-cache\hub\models--black-forest-labs--FLUX.2-klein-4B\snapshots\e7b7dc27f91deacad38e78976d1f2b499d76a294`. Set this exact directory as `LOCAL_MODEL_PATH` to load it directly, or leave that setting empty to use the cached repository ID. `MODEL_DIR` was not used by the loader and has been removed. `GET /api/v1/images/providers` reports the active model source.

Example hosted request (choose an ID returned by OpenRouter's image catalog):

```json
{"provider":"openrouter","model":"your-provider/image-model","prompt":"Three red apples on a table"}
```

For hosted requests omit width, height, steps and seed: support differs by image model. Metadata records the actual returned image dimensions and leaves unsupported settings null. The API validates the configured key and selected model before queueing, but a key can expire or credits can run out before the worker executes. A queued hosted job needs the same configured key after an API restart.

For the full project overview and module status, see the [repository README](../README.md) and [module map](MODULES.md). The [interactive call graph](module1_call_graph.html) traces this module's current runtime. Scene analysis is separate; generating a parent image does not run it automatically.

## Start the API

```powershell
& .\GridBasedIGVenv\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Use **one API process**. The GPU worker serializes requests within that process; multiple Uvicorn workers would each load a model and create their own GPU worker.

The default local API limits width and height to multiples of 16 from 256 through 512, and 1 through 8 inference steps. These conservative defaults reflect the verified 8 GB GPU setup. Restart the API after editing code or `.env`. `requirements.txt` records the tested direct dependency versions; the existing environment uses the CUDA 12.9 build of PyTorch (`2.8.0+cu129`). When recreating the local environment, install the matching CUDA wheel through PyTorch's CUDA index rather than a CPU-only build.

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
