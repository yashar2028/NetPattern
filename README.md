# NetPattern

NetPattern is a platform for developing CNNs for imaging tasks visually, then using, tracking and
improving them. Users bring their images (PNG, JPEG, DICOM, NIfTI), build a network on a canvas,
train it on the hardware tier they choose, evaluate it, and call it from their own software
through a REST API. Every model lives in its own Nix-pinned sandbox, so it behaves the same way
in the future as it does today.

Documentation for contributors: [architecture](docs/architecture.md), [extending](docs/extending.md),
[deploying on a VM](docs/deploy.md), [scaling to more machines](docs/scaling.md) and
[CONTRIBUTING.md](CONTRIBUTING.md).

## Stack

- Frontend: React (JavaScript), Vite, React Router, Axios.
- Backend: FastAPI, SQLAlchemy async, Alembic, PostgreSQL.
- Worker: the same backend image. It claims jobs from a PostgreSQL queue and runs them in
  Nix-pinned environments, isolated with bubblewrap.
- Engine (`backend/engine`): the PyTorch engine (datasets, models, layer graphs, training,
  metrics). It runs **only** inside sandbox environments built from `backend/engine/flake.nix`.

## Repository layout

- `frontend/`: the Vite app.
- `backend/app/`: the API, the worker (`workers/`), the sandbox boundary (`sandbox/`).
- `backend/engine/`: the engine package and its flake (environment templates, capability packs).
- `backend/examples/`: ready-to-run job requests.
- `sdk/python/`: a small Python client for deployed models.
- `docs/`: architecture, extending, deploy, scaling.
- `docker-compose.yml`: db, backend, worker, frontend. Overrides: `.gpu.yml` (NVIDIA), `.prod.yml`
  (production on a VM), `.worker-node.yml` (an extra worker machine).
- `scripts/backup.sh`: database + storage backup.

## Run

Everything runs in Docker; nothing runs directly on Windows (use Git Bash for the script).

```bash
./docker_run.sh
```

The script creates `.env` from `.env.example` with random secrets on the first run, adds the GPU
override when it finds an NVIDIA GPU, builds and starts the stack, waits for the API and then
follows the logs (Ctrl+C stops following, not the stack).

- Frontend: http://localhost:5173 (the header shows `backend: ok`)
- API: http://localhost:8000/health, docs at http://localhost:8000/docs
- PostgreSQL: `localhost:5434`

Other commands go to `docker compose` with the same files: `./docker_run.sh down`,
`./docker_run.sh logs worker`, `./docker_run.sh restart worker`. `./docker_run.sh up --cpu` (or
`--gpu`) overrides the GPU detection; `--no-follow` returns once the stack is up.

**GitHub Codespaces:** create a codespace (*Code → Codespaces*), then run `./codespaces_run.sh`.
It does the same, points the frontend at the forwarded API address and makes ports 5173 and 8000
public. Open the frontend from the *Ports* tab.

Without the scripts:

```bash
cp .env.example .env              # once; then set POSTGRES_PASSWORD and AUTH_JWT_SECRET
docker compose up --build
# with an NVIDIA GPU:
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

## Use the app

Open http://localhost:5173 and create an account (or sign in).
Use the main navigation to switch between project areas and **Account** to sign out.
Creation forms, run options, and history expand on demand; pipeline Task settings remain visible.

1. **Datasets**: create a dataset and upload a zip of your image folder. Each upload is a new
   version; "Profile" checks class counts, image sizes and problems.
2. **Sandboxes**: name a sandbox and its first pipeline together, choose an environment and a
   starting point, then open the editor. The default pipeline starts as a pretrained ResNet-18
   chain: Dataset → Transforms → Model → Trainer → Evaluator. You can add more pipelines from
   the sandbox page.
3. Click a node to edit it. In the Dataset node pick your dataset version. In the Model node
   choose a zoo model, or "Build custom layers instead" to open the layer editor, which shows each
   layer's output shape and problems as you edit.
4. **Run** saves the pipeline as a new version and starts a training run, a one-batch sanity
   check or a learning-rate finder on the hardware tier you pick. The run page shows progress
   live, then charts, the per-epoch table, evaluation (confusion matrix, per-class scores) and the
   misclassified images. "Report" opens a printable report; "Reproduce locally" downloads a bundle
   that rebuilds the exact environment with Nix.
5. **Sweep** (pipeline page) runs the pipeline over a grid of values, or as k-fold
   cross-validation; select runs on the sandbox page and **Compare** them.
6. **Register as model** (run page), then **Deploy** it on the Models page. The deployment page has
   a playground (with Grad-CAM explanations), copy-paste API snippets and the request log.
   **Export** gives weights, TorchScript and ONNX.
7. **API keys**: create an inference key (optionally for one deployment) to call models from your
   software. **Teams** share sandboxes and datasets with colleagues.

The first time a sandbox opens in the editor its environment starts, which can take a minute.
The status row shows engine startup and whether the pipeline is ready to run. Retry engine startup
from there if it fails. **Task settings** are visible in a compact strip above the pipeline canvas.
Both canvases fill the remaining workspace. Select a step, layer, or connection to open
its settings on the right; the graph stays in place. Press Escape or
click outside to close the panel. Panel motion follows the system's reduced-motion preference.
When a pipeline step is missing, **Add step** opens a picker: choose the step or drag it to the canvas.
In both the pipeline and layer editors, boxes stay within the visible canvas while you drag them.
Pan the background or zoom out for more room. Use **Fit View** to find boxes already off-screen.
In the layer editor, **Add layer** stays on the left. Search by name or purpose, filter by category,
and choose or drag a layer. Select **+** on a connection to insert a layer there using the same
picker. Click a node or connection (or focus it and press Enter or Space) to open its settings.
**Input** holds the input shape; layer settings contain parameters, connections, movement and
output selection. A connection’s menu lets you insert a layer or disconnect just that edge.
Escape or a click outside dismisses settings without closing the editor.
**Auto-arrange** lays out the current graph without changing connections; **Jump to selected layer**
centers the selected layer without moving any boxes. Open a node's warning badge to see what
needs attention and jump to a related setting. You can save a draft with model issues, but fix confirmed
issues before running it.

## Use the API

Interactive docs: http://localhost:8000/docs (OpenAPI at `/v1/openapi.json`).

1. Retrieve `GET /v1/auth/agreement` and review its terms and privacy text. `POST /v1/auth/register`
   requires `email`, `password`, `purpose`, `agreement_version`, and `accept_agreement: true`
   (with optional `full_name`); it records the accepted version and time. The current text is a
   **placeholder, not final legal terms**: replace both documents and change their version in
   `backend/app/core/agreements.py` before real-world use. Existing accounts are not backfilled.
   Registration (or `POST /v1/auth/login`) returns `access_token`. Send it as
   `Authorization: Bearer …`, or create an API key with `POST /v1/api-keys` and use that instead.
2. `POST /v1/sandboxes` creates a sandbox.
3. `POST /v1/datasets`, then upload a zip of your dataset folder with
   `POST /v1/datasets/{id}/versions` (multipart field `file`).
4. `POST /v1/sandboxes/{id}/pipelines` with a `spec`. In dataset nodes use
   `"dataset_version_id": "dsv_…"` (plus optional `"subpath"`) instead of `root`.
5. `POST /v1/sandboxes/{id}/runs` with `{"pipeline_version_id": "plv_…"}`.
6. Follow it with `GET /v1/runs/{id}/events/stream` (Server-Sent Events), then read
   `GET /v1/runs/{id}`, `GET /v1/runs` and `GET /v1/usage` (compute units = tier rate × seconds,
   see `GET /v1/hardware-tiers`).
7. Download the trained weights with `GET /v1/runs/{id}/checkpoints/best` (or `last`).
8. Predict with a completed training run: `POST /v1/runs/{id}/predict` (multipart) with image
   files in `files`, or a `dataset_version_id` (plus optional `subpath`). It starts a `predict`
   run in the training run's environment; its result lists one prediction per image, and
   segmentation masks are at `GET /v1/runs/{predict run id}/predictions/{file}`.
9. To serve a model, `POST /v1/models` with `{"run_id": …, "name": …}`, then `POST /v1/deployments`
   with `{"model_version_id": …, "name": …, "mode": "serverless" | "dedicated"}`.
10. Call the deployment with an inference key (`POST /v1/api-keys` with `"scope": "inference"`):

    ```bash
    curl -X POST http://localhost:8000/v1/deployments/<dep_id>/predict \
      -H "Authorization: Bearer $NETPATTERN_API_KEY" -F "files=@image.png"
    ```

    Or use the Python SDK in `sdk/python` (`Client().predict("dep_…", ["image.png"])`).

A training run interrupted by a worker crash is retried once and continues from its last
completed epoch. A dataset cannot be deleted while queued or running runs use it, and reruns
fail with `inputs_missing` when their data has been deleted.

Deleting a dataset (`DELETE /v1/datasets/{id}`) or one version
(`DELETE /v1/datasets/{id}/versions/{n}`) is a soft delete: list deleted datasets with
`GET /v1/datasets?deleted=true` (deleted versions with `GET /v1/datasets/{id}?include_deleted=true`)
and undo it with `POST …/restore` for `DATASET_RETENTION_DAYS` (30 by default). After that the
worker removes the files. Images uploaded for predictions are kept for
`PREDICT_INPUTS_RETENTION_DAYS` (30 by default).

## Train from the worker CLI (no account needed; for development)

```bash
# Test data: an Oxford-IIIT Pet subset (classification, segmentation masks, head boxes)
docker compose exec worker python -m app.datasets.samples oxford-pets
# …and synthetic NIfTI volumes, written by a sandbox job
docker compose exec worker python -m app.datasets.samples synthetic-nifti

# Submit a job and follow its live events
docker compose exec worker python -m app.workers.cli submit examples/train_resnet18_pets.json --wait
docker compose exec worker python -m app.workers.cli submit examples/train_unet_pets_segmentation.json --wait
docker compose exec worker python -m app.workers.cli submit examples/train_fasterrcnn_pets_heads.json --wait
docker compose exec worker python -m app.workers.cli submit examples/train_nifti_slices_2p5d.json --wait
docker compose exec worker python -m app.workers.cli submit examples/train_custom_cnn_synthetic.json --wait

# Other job kinds: sanity (overfit one batch), profile (dataset statistics)
docker compose exec worker python -m app.workers.cli submit examples/sanity_custom_cnn_synthetic.json --wait
docker compose exec worker python -m app.workers.cli submit examples/profile_pets.json --wait

# Manage jobs
docker compose exec worker python -m app.workers.cli list
docker compose exec worker python -m app.workers.cli status <job_id> --full
docker compose exec worker python -m app.workers.cli cancel <job_id>

# Editor features through a session process (shape inference, params, FLOPs, per-node issues)
docker compose exec worker python -m app.workers.cli session validate_architecture \
    --params-file examples/validate_graph_session.json
```

Each run writes `request.json`, `result.json`, `stderr.log` and `checkpoints/` to
`/data/runs/<job_id>` in the storage volume. Every event is also stored in `job_events`.

## Environments

- **Templates:** `pytorch-cpu` and `pytorch-cuda12`.
- **Capability packs** are added automatically when a pipeline needs them: `medical` for DICOM
  and NIfTI data, `detection` for detection metrics, `export` for ONNX export.
- Each environment gets its own generated `flake.nix` + `flake.lock` under `/data/envs/<id>`.

```bash
docker compose exec worker python -m app.workers.cli env --packs medical   # build or show one
docker compose exec worker python -m app.workers.cli verify-env            # locks re-evaluate identically
docker compose exec worker python -m app.sandbox.smoke                     # one engine job, no queue
```

Isolation is set by `SANDBOX_ISOLATION` in `.env`:
- `bwrap` (the default): each sandbox runs as `nobody` in its own namespaces, with no network,
  the Nix store and datasets read-only, and write access only to its run folder.
- `none`: for debugging the engine only.

## Worker capacity

One worker runs `WORKER_MAX_JOBS` jobs at once (default 1). Each job gets a bubble the size of its
hardware tier (`cpu`: 2 cores, `cpu-large`: 8 cores, `gpu`: 1 GPU + 4 cores; configurable), pinned
to its own cores and GPUs. See [docs/deploy.md](docs/deploy.md#worker-capacity-bubbles).

## Production

```bash
compose="docker compose -f docker-compose.yml -f docker-compose.prod.yml"
$compose pull && $compose up -d     # the images CI built (or: $compose up -d --build)
```

On every merge into `main`, CI uploads the backend and frontend images to GitHub's container
registry (`ghcr.io/yashar2028/netpattern-backend` and `-frontend`, tagged with the commit and
`latest`); production runs those instead of building. `IMAGE_TAG=<commit>` picks a version.

Once set up, merges into `main` deploy automatically after CI passes (`.github/workflows/deploy.yml`,
switched off until the repository variable `DEPLOY_ENABLED` is `true`).

Port 80 serves the app with the API on the same origin. See [docs/deploy.md](docs/deploy.md).

## Checks

```bash
docker compose exec backend pytest                                   # API, queue, sandbox runner
docker compose exec worker sh -c "cd engine && nix develop .#engine-dev --command pytest"
docker compose exec frontend npm run lint
docker compose exec frontend npm test
```

`backend/engine/flake.lock` pins nixpkgs for every environment. Commit it.

## Development notes

Install the pre-commit hooks (black, isort, flake8, ESLint, gitleaks) with:

```bash
pre-commit install
```

Create a migration:

```bash
docker compose exec backend alembic revision --autogenerate -m "describe change"
```

The worker does not auto-reload. After changing worker or sandbox code, run
`docker compose restart worker`.

If you run Nix from a git checkout outside Docker, Nix only sees files tracked by git. Run
`git add` on new files before `nix build`.
