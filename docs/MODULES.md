# Module map

This repository keeps related modules on one `main` branch. A module is identified by its directory and this map, not by a dedicated branch. Shared code is identified explicitly below.

| Area | Files | Role and status |
| --- | --- | --- |
| Module 1: parent image generation | `src/image_generation/config.py`, `model_manager.py`, `service.py`, `api.py` | Local FLUX.2 Klein generation, configuration, image and metadata persistence. End-to-end generation was checked through Swagger. |
| Module 1: API and jobs | `src/api/main.py`, `routes.py`, `generation_jobs.py` | FastAPI startup, bearer key, generation and DB Traversal routes, SQLite queue. This API layer will also serve later modules and needs coordinated changes. |
| Module 1: tests and reference | `tests/test_api_job_access.py`, `tests/test_generation_jobs.py`, `tests/test_image_generation.py`, `docs/module1_call_graph.html`, root `README.md` | API, queue and storage checks, interactive call graph, run instructions. |
| Module 2: scene analysis | `src/scene_analysis/` and related scene-analysis tests | Separate analysis code. Its presence in the repository does not mean it runs after Module 1 or is complete. |
| Legacy/experimental generation code | `src/image_generation/models.py`, `providers.py`, `repository.py` | Not called by the current FastAPI generation path; review before reusing for provider integrations. |

Generated images, the SQLite database, the API key, the virtual environment and model cache stay on the local machine and are excluded from Git.

## Find or update Module 1 later

- Browse `src/image_generation/` for model loading and image saving; browse `src/api/` for HTTP routes and job persistence.
- Open `docs/module1_call_graph.html` in a browser to follow the current calls. Update this graph when the request or provider flow changes.
- Run `git log --oneline -- src/image_generation src/api docs/module1_call_graph.html` to find changes to Module 1 and its shared API.
- After committing and pushing the verified Module 1 snapshot, tag that commit `module1-v1.0`. A tag names a specific repository snapshot. Later work can continue on `main` or a short-lived feature branch without losing the Module 1 milestone.
- The tag will include any Module 2 files present in that same commit; it marks the Module 1 milestone, not a separate Module 1-only repository.
