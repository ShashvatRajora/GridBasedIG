# Grid-Based Intelligent Image Generation (working title)

## Project purpose

Build an AI image-generation and editing system that makes **localized, non-destructive edits** to a generated image. Instead of sending the entire image through a new generation pass after every prompt, the system identifies the object or region affected by an instruction, regenerates only the required area with nearby visual context, then preserves the rest of the image exactly.

Example: for an image containing ten apples, the instruction _“remove the apple beside the cup”_ should identify that specific apple, reconstruct the table surface and any affected shadow around it, and leave the other apples, cup, lighting, and background unchanged.

## Core idea

The project begins with a parent image and converts it into a persistent **scene package**. The scene package tracks the image's editable parts rather than treating the image as one flat bitmap.

The system may divide the image into an `n × n` spatial grid, but the grid is an index for finding nearby content and caching work. It must **not** be the sole editing unit: real objects can cross grid boundaries and interact with their surroundings.

The primary editable unit is an object or semantic-region mask, supplemented by a surrounding context region when needed.

## Product principles

- Preserve pixels outside the approved edit region.
- Treat edits as non-destructive revisions; users can inspect, compare, undo, or branch from earlier versions.
- Use object-aware masks instead of arbitrary rectangular crops wherever possible.
- Regenerate only enough nearby context to preserve shadows, reflections, texture, occlusion, perspective, and lighting.
- Ask the user to disambiguate when an instruction could refer to multiple objects.
- Keep a structured record of the parent scene so repeated edits do not compound unnecessary distortion.

## User workflow

1. User enters a text prompt to create a parent image.
2. System generates the image and analyzes it into editable objects/regions.
3. User issues an edit instruction, such as “make the red apple green” or “remove the apple beside the cup.”
4. System resolves the intended target, highlights a proposed mask and impacted context region, and requests confirmation when confidence is low.
5. System performs local inpainting/regeneration, blends the result into the parent image, and runs quality checks.
6. System stores the result as a new revision and updates the scene package.

## Scene package: data to persist per image

| Item | Why it is needed |
| --- | --- |
| Parent image and immutable revision history | Enables undo, comparison, branching, and recovery from bad edits. |
| Object/region masks | Defines the exact editable areas. |
| Object labels and instance IDs | Distinguishes `apple #3` from every other apple. |
| Bounding boxes, grid cells, and spatial coordinates | Supports quick lookup and language such as “leftmost” or “near the cup.” |
| Object descriptions/embeddings | Helps match natural-language instructions to image content. |
| Scene relationships | Records concepts such as “apple is on table” and “cup is left of apple.” |
| Optional depth, edge, and segmentation maps | Helps preserve structure during local regeneration. |
| Generation metadata: model, prompt, seed, style/settings | Supports reproducibility and style-consistent edits. |
| Edit log and masks used per revision | Makes every change explainable and reversible. |

## Components to implement

### 1. Image generation service

**Responsibility:** Create the initial parent image from the user prompt.

**Inputs:** Prompt, style settings, aspect ratio, optional seed/reference image.

**Outputs:** Image file plus generation metadata.

**Implementation needs:**

- A text-to-image model or provider abstraction so models can be replaced later.
- Job queue/progress reporting for generation.
- Metadata persistence for reproducibility.
- Content safety and rate-limit handling if using a hosted model API. (can be implemented - as of now 1 image is being generated around 100 sec max)

### 2. Scene analysis and segmentation service

**Responsibility:** Convert a flat image into masks and structured scene data.

**Inputs:** Parent image.

**Outputs:** Instance masks, labels, bounding boxes, captions, and optional depth/edge maps.

**Implementation needs:**

- Promptable object segmentation model (for example, a SAM-family model).
- Object detection/captioning or vision-language model to label masks.
- Mask cleanup: remove noise, merge duplicates, separate instances, and refine edges.
- Stable instance identifiers, e.g., `apple-01`, `apple-02`.
- Spatial relation extraction: left/right, above/below, near, overlapping, contained in/on.

### 3. Grid and spatial index

**Responsibility:** Efficiently locate relevant objects and local context.

**Inputs:** Object masks and image geometry.

**Outputs:** Mapping of grid cells to object IDs and neighborhood queries.

**Implementation needs:**

- Configurable `n × n` grid or adaptive quadtree for very large images.
- Mapping from each mask to every cell it overlaps.
- Neighbor lookup with configurable context radius.
- Cache keys for regions that have already been analyzed.

**Important rule:** A grid cell is not an image layer. An object can span many cells, and an edit is selected from the object mask first.

### 4. Natural-language edit planner

**Responsibility:** Translate an edit prompt into a structured, safe edit plan.

**Inputs:** User instruction and scene package.

**Outputs:** Structured command, target IDs, requested change, confidence, and candidate context region.

**Example command:**

```json
{
  "operation": "remove",
  "target": {"label": "apple", "relation": "beside the cup", "instance_id": "apple-03"},
  "context_policy": "adaptive",
  "confidence": 0.91
}
```

**Implementation needs:**

- LLM/function-calling schema for operations: remove, replace, recolor, resize, move, add, and background edit.
- Grounding logic that matches descriptions to object IDs, locations, and relations.
- Ambiguity detection: if two apples are equally plausible, show selectable candidates instead of guessing.
- Impact classifier to determine whether neighbors must change.

### 5. Context and impact planner

**Responsibility:** Decide the smallest region that must be regenerated.

**Inputs:** Target mask, operation type, scene relationships, depth/edge information, and nearby objects.

**Outputs:** Expanded inpaint mask and context crop.

**Implementation needs:**

- Mask dilation for a small safety margin.
- Adaptive expansion when the target has a shadow, reflection, overlap, or intersects another object.
- Rules for operation types: recolor usually has a small region; object removal often needs more surrounding surface; moving an object affects both source and destination.
- Hard cap and user preview for unexpectedly large edit regions.

### 6. Local generation/inpainting service

**Responsibility:** Regenerate only the selected region while conditioning on its surroundings.

**Inputs:** Parent image, inpaint mask, context crop, edit prompt, and optional structure controls.

**Outputs:** Edited crop, composited candidate image, and model metadata.

**Implementation needs:**

- Inpainting-capable diffusion model.
- Crop-with-padding workflow: preserve enough visual context without regenerating the entire scene.
- Conditioning with edge/depth/reference guidance when available.
- Multiple candidates and ranking for difficult edits.
- Deterministic settings where supported, for debugging and reproducibility.

### 7. Compositing and quality assurance

**Responsibility:** Blend the local output into the full image and detect obvious failures.

**Inputs:** Original parent image, edited crop, target/context masks.

**Outputs:** Final candidate, quality score, and any review warnings.

**Implementation needs:**

- Feathered or multiband blending to avoid seams.
- Pixel-difference enforcement outside the approved context region.
- Boundary checks for color, texture, edge continuity, and lighting consistency.
- Vision-model comparison to confirm the requested change occurred and protected objects were retained.
- Automatic retry with a larger context ring only when validation fails.

### 8. Revision and asset store

**Responsibility:** Save images, masks, metadata, and edit lineage.

**Implementation needs:**

- Object storage for image assets and masks.
- Database tables/documents for scene graph, edit plans, revisions, and user projects.
- Parent-child revision graph rather than destructive overwrite.
- Efficient mask encoding and versioned schema migrations.

### 9. Editing interface

**Responsibility:** Let a user prompt, inspect targets, correct the AI, and manage history.

**Implementation needs:**

- Prompt box and initial generation controls.
- Image canvas with hover/clickable object-mask overlay.
- Preview of target mask and affected context before running an edit.
- Candidate selector when the target is ambiguous.
- Before/after slider, history timeline, undo/redo, and revision branching.
- Manual mask paint/add/subtract fallback for imperfect segmentation.

## MVP scope

Start with images where object boundaries are visible and edits are easy to evaluate: tabletop scenes, product shots, simple interiors, or stylized illustrations with 3–8 primary objects.

Support only these initial operations:

1. Remove an object.
2. Replace one object with another.
3. Recolor an object.
4. Add a small object to a chosen region.

For the first release, avoid or clearly label as experimental:

- Faces and identity-sensitive edits.
- Text embedded in images.
- Dense crowds and fine repeated patterns.
- Transparent, mirrored, or strongly reflective materials.
- Large global changes such as “change day to night” or “use a different camera angle.”

## Suggested delivery phases

### Phase 0 — Proof of concept

- One image-generation model and one inpainting model.
- Manual click-to-select mask, no natural-language grounding required yet.
- Local mask editing with crop, padding, blend, and before/after result.
- Validate that unchanged pixels outside the context region remain identical.

### Phase 1 — Object-aware editing MVP

- Automatic segmentation and labeling.
- Object selection from natural language plus click-to-correct fallback.
- Scene package and revision history.
- Remove/replace/recolor operations.
- Basic QA and retry flow.

### Phase 2 — Intelligent context and reliability

- Relationship graph and adaptive context selection.
- Shadow/reflection/occlusion-aware edit expansion.
- Candidate ranking and automated visual validation.
- Metrics dashboard for edit success, protected-region drift, latency, and user corrections.

### Phase 3 — Differentiated product features

- Layer-like object management.
- Collaborative projects and shareable edit history.
- Edit branching and reusable scene components.
- Domain-specific models/workflows for e-commerce, design, education, or game assets.

## Success metrics

| Metric | What good looks like |
| --- | --- |
| Target selection accuracy | The intended object is selected without correction. |
| Protected-region drift | Pixels outside the approved edit/context mask change minimally or not at all. |
| Edit success rate | The requested semantic change is visible and correct. |
| Boundary quality | No visible seams or abrupt texture/lighting transitions. |
| Context efficiency | The smallest practical area is regenerated. |
| Repeat-edit reliability | Quality remains acceptable after several sequential edits. |
| User correction rate | Users rarely need to redraw masks or choose another candidate. |
| Latency | Preview and final edit complete quickly enough for an interactive workflow. |

## Main technical risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Incorrect or incomplete segmentation | Provide click/manual-mask correction and retain editable masks. |
| Ambiguous language | Present object candidates and ask for confirmation instead of silently choosing. |
| Seams after inpainting | Use overlap/context padding, blending, and automatic boundary validation. |
| Shadow/reflection artifacts | Expand the context region using relations/depth; retry with a larger region if needed. |
| Repeated edits degrade quality | Keep non-destructive revisions and, where possible, use the cleanest suitable ancestor plus prior masks rather than repeatedly transforming a compressed output. |
| High inference cost or latency | Cache scene analysis, use local crops, asynchronous jobs, and lower-cost preview models. |
| Object labels drift after edits | Re-run targeted segmentation and update only affected scene-package records. |

## Key design decision

The project should be positioned as **persistent, object-aware, bounded-region image editing**, not simply as “grid-based image generation.” The grid is valuable infrastructure for spatial lookup and locality, but the durable competitive value comes from accurate object masks, edit planning, scene memory, non-destructive revisions, and quality verification.
