# GridBasedIG

GridBasedIG is a project for creating an image and then making **localized, non-destructive edits** to objects within it. The intended workflow identifies the object named in an edit request, regenerates only the affected region with nearby context, and preserves the rest of the image. A spatial grid will help locate objects; object masks, rather than grid cells alone, define what can be edited.

For example, a request to remove an apple beside a cup should change the apple and the table surface it covered without regenerating the entire picture.

## Planned workflow

1. Generate or supply a parent image and save its generation details.
2. Analyze the scene into labeled objects, masks, and spatial relationships.
3. Match an edit instruction to a particular object or region; ask for clarification when ambiguous.
4. Determine the affected region and regenerate it with surrounding visual context.
5. Check the result and save it as a new revision, retaining the earlier image.

The full editing workflow is **not implemented yet**. The table below distinguishes working components from planned ones.

## Project status

| Component | Status | Location |
| --- | --- | --- |
| Module 1: parent image generation | Verified local FLUX.2 Klein 4B path, plus an optional OpenRouter adapter awaiting a real-key test; both use the authenticated job queue, SQLite records, PNG/JSON output, and Swagger endpoints | [`src/image_generation/`](src/image_generation/) and [`src/api/`](src/api/) |
| Module 2: scene analysis | Code exists and is being developed separately; it is not triggered automatically by Module 1 | [`src/scene_analysis/`](src/scene_analysis/) |
| Grid indexing, instruction planning, local editing, quality checks, revision UI | Planned | [Project design](projectinfo.md) |

One compatible Diffusers model can be configured per local installation. OpenRouter is the first hosted adapter; other providers need separate integrations. User-provided image editing is reserved for a later module.

## Documentation

- [Module map](docs/MODULES.md): ownership, status, and Git milestone guidance.
- [Module 1 guide](docs/MODULE1.md): local setup, Swagger workflow, access key, and job deletion.
- [Module 1 interactive call graph](docs/module1_call_graph.html): the current function and data flow.
- [Project design](projectinfo.md): intended workflow and future components.

Local model weights, virtual environments, secrets, SQLite records, and generated images are excluded from Git.
