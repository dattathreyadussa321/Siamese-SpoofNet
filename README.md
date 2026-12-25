# Siamese-SpoofNet 2027

Local CPU demonstration for comparing two signature images. The project was created in the requested empty directory. [Delivery report](docs/delivery.md) · [Measured results](docs/results.md) · [Research draft](docs/research_paper.md) · [Architecture](docs/architecture.md)

![Verification page](docs/workspace.png)

## Launch

The Docker design uses one initialization job, FastAPI inference, a React build served by Nginx, and an optional test runner. Run from this folder with Docker Desktop in Linux container mode or Docker Engine with Compose. The first build requires network access. Use one server on port 8080 at a time.

```sh
docker compose up --build
```

Open [the app](http://localhost:8080), [API docs](http://localhost:8080/api/docs), [health](http://localhost:8080/api/health), [readiness](http://localhost:8080/api/ready), [model information](http://localhost:8080/api/models) or [sample metadata](http://localhost:8080/api/test-samples). Swagger UI may require network access for its own browser assets. Model inference has no remote calls.

```sh
docker compose up -d --build
docker compose ps
docker compose logs -f
docker compose --profile test run --rm tests
docker compose down
```

The CPU, test and GPU Compose definitions validated here. Docker Desktop returned HTTP 500 during engine requests, so container execution remains unverified. The local app was run using the native fallback instead.

### This Windows computer

The running fallback binds to 127.0.0.1:8080. Restart it from PowerShell in this project using the following command. It uses the pre-existing Python 3.12 environment and project-local .local/runtime additions. This path is machine-specific. Keep .local/runtime on this computer.

```powershell
.\scripts\native.ps1
```

Use Ctrl+C for a foreground launch. For the background launch, identify its PID by checking the listening port and command line before stopping it. Only stop the project process. The PID recorded in docs/delivery.md is valid for the delivery session only.

### Optional acceleration

```sh
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

Requires a compatible NVIDIA driver, CUDA 12.8-compatible container support and Compose GPU support. The API reports the device PyTorch actually selects. GPU execution has not been tested. Dockerfiles for training, serving and testing share the root Dockerfile and named stages. The frontend has its own Dockerfile. On Linux, set APP_UID and APP_GID to a user with write permission to the two bind-mounted directories if appropriate. The default backend runs as container root for bind-mount compatibility. Nginx uses an unprivileged image.

## User manual

1. Supply a trusted original on the left and the questioned image on the right. Drop or browse for PNG or JPEG files up to 6 MiB and 8 megapixels with neither side over 4096 pixels. Use dark ink on light paper. Trust in the original comes from you.
2. Alternatively, select a fictional pair. Replace either image or click Analyze Signature. Clear and Reset remove the current comparison. Use Run all test cases for the software fixtures.
3. Review the label alongside scores, replay warning, maps and uncertainty. A green match does not establish authenticity. A red result indicates a mismatch. Purple indicates suspected manipulation. Amber calls for more evidence. The demonstration missed the real AI fixture.
4. Use History to filter and search records, export JSON or CSV, or delete them. Performance shows synthetic measurements only. Screenshots show [evidence](docs/evidence.png) and [mobile dark mode](docs/mobile.png).

## Storage and privacy

The application is unauthenticated. Use on a trusted single-user computer only. Restrict filesystem permissions. Keep uploads, analysis history and research data out of shared folders. Multipart temporary files are released at request end. Maps exist only in process memory for up to eight recent analyses and in the current page. Deleting history removes cached maps from the server. Browser downloads are separate copies. No raw uploads are kept by the app after processing.

History under storage/history/analysis_history.json includes analysis metadata and sensitive SHA-256 and perceptual fingerprints. HISTORY_LIMIT defaults to 250 entries and zero disables new history. Use REPLAY=warn for pair plus history checks, pair for pair-only checks or off to suppress warnings. Configure through .env before Docker startup. Offline inference uses local storage/checkpoints, storage/datasets, storage/logs and storage/reports. Large or sensitive artifacts are excluded from Git. Test samples are synthetic and versionable.

## Experiments

The init job prepares the corpus and reuses compatible checkpoints. To rerun the optional compact model and ablations after startup, use the following commands. Run them sequentially. The results will appear under Performance.

```sh
docker compose run --rm --no-deps backend python -m training.experiment
docker compose run --rm --no-deps backend python -m evaluation.robustness
```

With a configured native environment, use python -m training.initialize, python -m training.experiment, python -m evaluation.robustness and python -m evaluation.summarize. The latter writes docs/results.md. Run python -m pytest -q tests against a running local server to include browser verification. Set BASE_URL for an alternate server. Tests use headless Edge on Windows and Playwright Chromium on Linux. Use an isolated demo history during tests as browser actions exercise real storage.

Set LOSS_WEIGHTS to four comma-separated weights for identity, spoof, graph and compactness losses before training in a fresh store. Default values are 1,1,0.2,0.01. Setting a weight to zero disables that loss. The [dataset card](docs/dataset_card.md) covers separate authorized research imports. See [model card](docs/model_card.md) for optional local ViT adaptation, active components and limitations.
