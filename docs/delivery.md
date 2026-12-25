# Delivery report

Project folder on this computer

```text
E:\TFI\Projects\Signature forgery detection  compare two signatures with a Siamese CNN
```

## Running system

[Open the local app](http://localhost:8080). Demonstration mode uses CPU. FastAPI serves the compiled React, TypeScript and Tailwind application directly on this machine. At delivery the native Uvicorn PID was 16564. Before switching to Docker, confirm the matching process with Get-CimInstance Win32_Process -Filter "ProcessId=16564" and check that it is the project's uvicorn backend.main:app server on port 8080. Stop only that verified process using Stop-Process -Id 16564. For all launch, test, logs and shutdown commands see [README](../README.md).

The folder initially contained no baseline. SSN-1.0 was trained from scratch on 96 synthetic training writers with 32 validation writers and 40 held-out test writers. Native execution used Python 3.12, PyTorch 2.9.1+cpu, OpenCV 4.10.0, scikit-image 0.24.0 and FastAPI 0.110.0. The native test client used a local HTTPX 0.27.2 compatibility install. Docker uses separate dependency pins. Inference combines visual and graph cosines with gated weighting. Texture classification, outlier detection and duplicate checks are independent. A compact ConvNeXt V2 experiment is recorded separately.

* Serving weights are in storage/checkpoints/ssn.pt. Experimental weights are in storage/checkpoints/compact_v2.pt.
* test_samples contains the fictional gallery and provenance manifest. The generated AI image was excluded from training and threshold selection.
* storage/reports includes metrics.json, gallery.json, robustness.json, compact_v2.json and a computed cross_attention.png token matrix. storage/logs holds the loss traces. The common-pair comparison in robustness.json supersedes the compact experiment's batch-local comparison.
* [Measured tables](results.md) include every expected and actual gallery result. [Workspace](workspace.png), [evidence](evidence.png) and [mobile](mobile.png) screenshots came from Playwright.

## Verification

TypeScript and Vite production build passed. All 13 software tests passed locally, including a headless Edge workflow exercising manual uploads, samples, replay, evidence, reset, history search, performance and theming. The native service preserved 15 of 15 history IDs across a restart. The package lock passed an npm ci dry run. The frontend build warned that the main JavaScript bundle exceeded 500 kB. Native tests emitted dependency deprecation warnings.

The statistical gallery passed 7/8 expectations. The generated image received INCONCLUSIVE because its geometry was outside the validation range. The simulated edit was classified AI-GENERATED. The reference duplicate matched and raised a replay warning. The other classifications were ORIGINAL for the variation, FRAUD for the unrelated writer and INCONCLUSIVE for the lattice, low resolution and blank. No thresholds were changed in response to gallery results.

The clean baseline achieved 160/160 pair accuracy. The compact comparison achieved 157/160. Full acceptance achieved 196/200 clean decisions, 195/200 after JPEG compression and 155/200 after downsampling. No real-world accuracy claim is warranted.

## Unverified items

Docker Desktop 28.3.3 CLI with Compose 2.39.2 validated service definitions. The desktop-linux engine API returned HTTP 500 with context deadline exceeded on version, image and container queries. Both docker compose up -d --build and docker compose --profile test run --rm tests stopped before container execution. Container builds, health checks, Nginx routing and Docker restart persistence remain unverified. The local application bypasses those components.

GPU, DINOv3/DINOv2, LoRA training, real skilled forgeries, genuine biometric datasets, unseen-generator cohorts and cross-dataset transfer were not evaluated. Optional research code is separate from serving. There is no validated real AI detector. See [research draft](research_paper.md), [dataset card](dataset_card.md), [model card](model_card.md) and [architecture](architecture.md).
