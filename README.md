# YOLOv8 Logo Detection — Training API

REST API for fine-tuning YOLOv8 models on logo detection datasets, backed by an in-process job queue (no external broker — no Redis, no separate worker service). Datasets come from Roboflow, or from your own raw label exports built into a trainable dataset via `POST /preprocess_data`.

## Contents

- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Running](#running)
- [Web UI](#web-ui)
- [API Endpoints](#api-endpoints)
- [Request Body Reference](#request-body-reference)
- [Dataset Formats](#dataset-formats)
- [Training Pipeline](#training-pipeline)

## Architecture

```
POST /train_roboflow_data ──┐
                            ├─▶ FastAPI ──enqueue──▶ JobQueue ──▶ worker subprocess ──▶ YOLOTrainBackend
POST /train_local_data ─────┘                                                                │
                      │                                                          [download] → train → evaluate
                GET /jobs/:id                                                                 │
                GET /queue                                                           models/{job_name}/
                DELETE /jobs/:id
                POST /preprocess_data ──▶ builds/updates a dataset at output_path from raw_path
```

The API layer is separate from training execution. When a training request comes in, the API validates the payload, enqueues a job in memory, and immediately returns a `job_id` and `job_name`. A background dispatcher thread (started with the API — nothing extra to run) picks jobs off the queue one at a time and runs the pipeline in its own worker subprocess, so a running job can still be canceled by terminating it.

- `/train_roboflow_data` downloads the dataset into `dataset/{job_name}/` first.
- `/train_local_data` trains **in place** on an already-preprocessed dataset at any filesystem path — nothing is copied.
- Model weights and evaluation results go to `models/{job_name}/` by default, or to `{output_path}/{job_name}/` if `output_path` is given — so multiple jobs can share one `output_path` without colliding.

> **Note:** the queue itself lives in memory — restarting the API drops queued jobs and stops a running one (they are listed as failed afterwards). Finished job records are persisted under `logs/jobs/` and reloaded on start. Datasets and models already written to disk are unaffected.

## Project Structure

Code is grouped by responsibility: `app/api/` is the HTTP layer only (one router per
feature); the logic it calls lives in the other packages, which know nothing about HTTP.

```
├── app/                        # Python package — start with: python -m app
│   ├── __main__.py             # Entry point (uvicorn on port 1234)
│   ├── main.py                 # FastAPI app: logging, middleware, routers, web UI
│   ├── config.py               # Paths (dataset/, models/, logs/, .cache/, web/) and shared constants
│   ├── logging_setup.py        # Rotating logs/api.log + console, shared by API and workers
│   │
│   ├── api/                    # HTTP routes — one module per feature
│   │   ├── training.py         #   POST /train_roboflow_data, /train_local_data
│   │   ├── preprocess.py       #   POST /preprocess_data
│   │   ├── jobs.py             #   GET/DELETE /jobs/{id}, DELETE /jobs/{id}/project, GET /queue
│   │   ├── job_monitor.py      #   /jobs/{id}/monitor, /plot, /logs
│   │   ├── health.py           #   GET /health
│   │   ├── dataset_root.py     #   /settings — the dataset root the UI works in
│   │   ├── datasets.py         #   dataset list / info / details / rename / classes
│   │   ├── dataset_import.py   #   zip upload / server-folder import
│   │   ├── dataset_pipeline.py #   re-index, split (preprocess), repoint state
│   │   ├── dataset_images.py   #   image preview list + image/thumbnail files
│   │   ├── labeling.py         #   /labeling/* — Label tab: upload, save boxes, add class, delete, pre-label
│   │   ├── model_files.py      #   /model-files/* — Models tab: scan a folder, info, rename, delete
│   │   ├── model_test.py       #   /test/* — Test tab
│   │   ├── model_export.py     #   /export/* — Export ONNX tab
│   │   ├── system.py           #   /models/available, /system/status
│   │   ├── web_ui.py           #   serves web/ at /ui
│   │   ├── middleware.py       #   request logging
│   │   ├── errors.py           #   domain errors -> HTTP errors
│   │   └── job_lookup.py       #   the job queue instance + job lookup helpers
│   │
│   ├── schemas/                # Pydantic request/response models (training, jobs, datasets, …)
│   │
│   ├── datasets/               # Dataset files on disk
│   │   ├── dataset_model.py    #   Dataset / Folder description
│   │   ├── dataset_loader.py   #   recognise + load a dataset (split or flat layout)
│   │   ├── dataset_discovery.py#   find all datasets under the root, summaries
│   │   ├── dataset_root.py     #   current root + known roots (ui_settings.json)
│   │   ├── yolo_format.py      #   data.yaml / classes.txt / notes.json, label files
│   │   ├── label_index.py      #   cached per-folder label index, class stats, image pages
│   │   ├── image_files.py      #   image listing, safe lookup, thumbnails
│   │   ├── class_rename.py     #   rename classes
│   │   ├── dataset_rename.py   #   rename a dataset folder, repair data.yaml path
│   │   ├── dataset_import.py   #   import from zip / folder
│   │   ├── reindex_merge.py    #   re-index: merge labeled exports, one class list
│   │   ├── preprocess_state.py #   .preprocess_state.json (+ stale-path checks)
│   │   ├── build_info.py       #   dataset_info.json + folder details summary
│   │   ├── paths.py            #   path helpers, name validation
│   │   ├── yaml_files.py       #   read / atomic-write YAML
│   │   └── errors.py           #   DatasetError
│   │
│   ├── training/               # Training pipeline (runs in the worker process)
│   │   ├── trainer.py          #   YOLOTrainBackend: Roboflow download -> train -> evaluate
│   │   ├── preprocess.py       #   split flat sources into a trainable dataset
│   │   ├── dataset_validation.py#  validate a prepared dataset
│   │   ├── progress_reporter.py#   progress.json for the monitor
│   │   └── device.py           #   cpu / cuda device check
│   │
│   ├── jobs/                   # In-process job queue
│   │   ├── job_queue.py        #   dispatcher thread, one worker subprocess per job
│   │   ├── worker.py           #   worker subprocess entry point
│   │   ├── job_record.py       #   job record (logs/jobs/{id}/job.json)
│   │   ├── job_files.py        #   per-job file paths
│   │   ├── log_stream.py       #   throttled progress-bar output for train.log
│   │   ├── result_plots.py     #   confusion matrix / PR curves of a finished job
│   │   └── project_files.py    #   project folders: find weights to test, delete a project
│   │
│   ├── labeling/               # Label tab: write labels, sync to re-index/split copies, upload, add class, pre-label
│   ├── model_files/            # Models tab: find weights under a folder, checkpoint info, rename / delete
│   ├── inference/              # Test tab: load one model, predict, checkpoint epoch info
│   ├── model_export/           # .pt -> ONNX (+ OpenVINO) in a subprocess, onnxruntime check
│   └── system/                 # GPU / memory / disk status, model picker catalog
│
├── web/                        # Web UI (plain HTML/CSS/JS, no build step) served at /ui
│   ├── index.html
│   ├── css/                    # base, layout, forms, dialogs, then one file per tab/feature
│   └── js/                     # utils, router, then one file per tab/feature; boot.js last
│
├── run.sh                      # Start the API
└── requirements.txt            # Python dependencies
```

The JS files are plain scripts sharing one global scope, loaded in the order listed in
`web/index.html` (`boot.js` must stay last). CSS files are also order-sensitive (cascade).

Output directories (created automatically):

```
├── dataset/{job_name}/         # Roboflow-downloaded dataset for each job
└── models/{job_name}/          # Trained model weights & plots for each job
```

Raw data and preprocessed (output) datasets live wherever you point `raw_path` / `output_path` / `dataset_path` — neither has to be under `dataset/`.

## Setup

Requirements: Python 3.10+, a CUDA-capable GPU (recommended — falls back to CPU).

```bash
pip install -r requirements.txt
```

## Running

```bash
python -m app

# Tail the rotating log file (API + worker share it):
tail -f logs/api.log
```

The job queue and its worker start automatically with the API — there's no separate worker process or service to install or run. Interactive API docs are available at `http://localhost:1234/docs` once the API is running.

## Web UI

Open **`http://<host>:1234/`** (redirects to `/ui/`). Nothing extra to install or build — it's served by the same API process.

**Dataset root** (top-right picker): the folder the UI works in — the project's `dataset/` by default. Choose *Add / manage folders…* to add another, e.g. `/home/ai-model/logo-detection/3.0/dataset`. The list and the current choice are saved in `ui_settings.json`.

| Tab | What it does |
|---|---|
| **Datasets** | Lists every YOLO dataset found under the dataset root (any depth). *Prepared* = has a `data.yaml` with splits (trainable); *Source* = flat `images/` + `labels/` export (e.g. Label Studio YOLO export). Shows the **class index → data name** table with box/image counts per class. **Rename** a dataset folder (symlinks and `.preprocess_state.json` entries in other datasets that point at it are updated) or **edit class names** (indices — and so label files — stay unchanged). **Import** a zip upload or a folder already on the server. |
| **Datasets → Images** | The image preview is part of the Datasets tab: switch the selected dataset between **Overview** and **Images**. Images shows the chosen folder (split) with boxes drawn and class names on each box; filter by class, file name, or unlabeled/empty images; click for a full-size view (← → to browse, B toggles boxes). Picking another dataset in the list keeps the Images view. |
| **Label** | Built-in box editor. Pick a folder (or create a new labeled folder), **upload** new images (button or drag-drop) or open an already-labeled image, then draw / move / resize / delete boxes and pick their class. **Save** writes the YOLO label and also updates the image's copies made by re-index and split (class ids remapped by name, missing classes appended), so the next training uses the fix. Extras: **Suggest boxes** with the model loaded in the Test tab, **add a class**, **delete an image** (and its copies), undo/redo, zoom. Keys: `1–9` class · `Del` delete box · `Esc` deselect · `← →` prev/next (saves first) · `Ctrl+S` save · `Ctrl+Z/Y` undo/redo · `+ − 0` zoom. |
| **Train** | The `1.labeled → 2.re_index_label → 3.preprocessed → train` pipeline: **(1) Re-index** — merge labeled folders into one folder with a single `classes.txt` (like `merge_relabel.py`, but existing class indices are kept, new names appended, and images already merged are skipped). **(2) Split** — add the re-indexed images to a prepared dataset (`POST /preprocess_data` logic: only images not split before are added). **(3) Train** — queue a job (`POST /train_local_data`). Starting weights can be a pretrained checkpoint or a previous run's `best.pt`. **Colour augmentation** presets set `hsv_h` / `hsv_s` / `hsv_v` / `fliplr`: *Default*, *Logo in many colours — same class* (hue ±0.4, brightness ±0.6, no flip), *Classes that differ only by colour* (no hue shift), or custom values. |
| **Monitor** | Job list plus, per job: stage, epoch/batch progress bars, ETA, live loss and mAP charts (with an epoch table), the worker's live stdout/stderr, process PID/exit code, final metrics or the error traceback, and GPU/RAM/disk usage. Cancel queued or running jobs. **Delete project** removes a run that trained badly or was canceled: its output folder (weights, plots) and its log/record (a running job is canceled first; the dataset is not touched). |
| **Models** | Enter a folder path (absolute or project-relative; recent paths are remembered), then **Scan** — it is searched recursively for `.pt`, `.onnx`, `.engine` and `.torchscript` files, grouped by project (the folder above `train*/weights/`), with `<project>.pt` / `best` / `last` tagged. Per file: **info** (saved epoch, mAP / P / R, classes, training data — read from the checkpoint), **Test** (opens it in the Test tab), **Export** (ONNX tab), **Rename** (same folder) and **Delete**. **Delete project** removes a whole project folder (weights, plots, results; plus its job record and log if it was a training job — refused while that job runs, for folders holding a dataset, and for the scanned folder itself). **Download** (per project) gives `<project>.zip` with `metrics results/` (results.png, confusion matrices, P / R / PR / F1 curves), `<project>.onnx` (the project's `best.onnx`, renamed — converted from `best.pt` first if it is missing or older) and `class_mapping.txt` (`{'0': 'name', ...}`). Endpoints: `GET /model-files/scan?path=`, `GET /model-files/info?path=`, `POST /model-files/rename`, `DELETE /model-files/file?path=&root=`, `DELETE /model-files/project?root=&project=`, `GET /model-files/package/check?root=&project=`, `GET /model-files/package?root=&project=`. |
| **Test** | Try a model: (1) pick a **project** — the weights are found automatically by searching its folder recursively for `<project>.pt`, else the newest `best.pt` (the newest project is preselected) — or type any weights path (absolute or project-relative), (2) **Load model** on a chosen device — it stays loaded in the API process until unloaded or replaced, (3) drop / choose / paste images to see detections drawn with class + confidence, timing, and a detection table. Confidence, IoU and image size are adjustable; *Re-run all* reapplies them. Endpoints: `POST /test/load`, `POST /test/predict` (raw image body), `GET /test/model`, `POST /test/unload`, `GET /test/projects`. |
| **Export ONNX** | Convert trained weights to ONNX: (1) enter a `.pt` path — shows its classes, training size and any exports already next to it (flagged if older than the `.pt`), (2) options: image size (default = trained size), batch, opset, device, simplify, dynamic axes, FP16 (GPU only), optionally OpenVINO too, (3) **Convert** — written next to the `.pt` as `<name>.onnx` (replacing an older one), then opened with onnxruntime to show input/output shapes, the embedded label mapping and a CPU test-inference time. Download the `.onnx` (or the OpenVINO folder as a zip) or open it in the Test tab. The conversion runs in a separate process; one at a time. Endpoints: `GET /export/inspect?path=`, `POST /export/onnx`, `GET /export/download?path=`, `GET /export/status`. |

Typical retraining loop: label in the **Label** tab (or **Datasets → Import** a YOLO zip) into `1.labeled` → **Train → Re-index** into `2.re_index_label` → **Split** into `3.preprocessed` → **Train** → **Monitor**.

**Folder details (`dataset_info.json`).** Every Re-index and Split run writes a `dataset_info.json` into the target folder: a one-line `summary` (e.g. *Prepared dataset · 1,271 images · 19 classes · split train-val-test 0.7-0.3-0.0 (890 / 381 / 0) · from 2.reindex*), the configured `split_ratio`, and a `history` of runs (time, sources, ratio, images added). When you pick an existing folder in the Train tab, the UI reads it and shows these details, and pre-fills the val/test ratio with that dataset's ratio so new images are split the same way. Folders created before this file existed show details measured from their contents; the file is written on their next run. The Datasets tab shows the same details plus the full run history (`GET /datasets/details?id=`).

> Split records each image by absolute path (`.preprocess_state.json`). If the prepared dataset was split from a different copy of the same folder (e.g. the share vs a local copy), the UI detects it and offers to **repoint** the records first (a backup is kept) instead of adding duplicates. Images with `.jpg/.jpeg/.png/.bmp/.webp` extensions are included.

Per-job files live in `logs/jobs/{job_id}/`: `train.log` (worker output), `progress.json` (live progress), `job.json` (job record — so the job list survives an API restart; jobs that were running when the API stopped are shown as failed). Thumbnails are cached in `.cache/thumbs/`.

> The UI has no authentication — like the rest of the API, expose it only on a trusted network.

### UI endpoints

Dataset ids are paths relative to the dataset root (e.g. `1.labeled/pea_all`).

| Endpoint | Purpose |
|---|---|
| `GET /datasets` | All discovered datasets + group folders |
| `GET /datasets/info?id=` | Summary + class table with per-class counts |
| `POST /datasets/rename` `{id, new_name}` | Rename a dataset folder |
| `PUT /datasets/classes` `{id, names}` | Rename classes (same count/order) |
| `POST /datasets/repair-yaml` `{id}` | Point `data.yaml` `path` at the dataset's current folder |
| `POST /datasets/import/upload?name=&group=` | Import a zip (raw request body) |
| `POST /datasets/import/folder` `{source_path, name, group, mode}` | Import a server folder (`copy` or `symlink`) |
| `GET /settings`, `PUT /settings/root` `{path}`, `DELETE /settings/root?path=` | Dataset root: current / switch (adds it) / forget |
| `POST /datasets/reindex` `{sources, output_id \| output_name, output_group}` | Re-index labeled folders into one flat folder |
| `POST /datasets/preprocess` `{sources, output_id \| output_name, output_group, val_ratio, test_ratio}` | Split into a prepared dataset (409 `stale_state` if records point at another copy) |
| `POST /datasets/repoint-state` `{target_id, source_id}` | Repoint a prepared dataset's split records to this source's images |
| `GET /datasets/images?id=&folder=&offset=&limit=&class_id=&q=&unlabeled=` | Page of images with parsed boxes |
| `GET /datasets/file?ds=&folder=&path=&thumb=` | Image or thumbnail |
| `POST /labeling/folders` `{name, group, class_names}` | Create an empty labeled folder |
| `POST /labeling/upload?id=&name=` | Add an image (raw request body) to a flat folder's `images/` |
| `GET /labeling/copies?id=&folder=&path=` | The image's re-index / split copies |
| `PUT /labeling/labels` `{id, folder, path, boxes}` | Save boxes (and sync them to the copies) |
| `DELETE /labeling/image?id=&folder=&path=` | Delete an image + label (and its copies) |
| `POST /labeling/classes` `{id, name}` | Append a class |
| `POST /labeling/prelabel` `{id, folder, path, conf}` | Boxes suggested by the Test tab's model |
| `GET /jobs/{id}/plot?split=&name=` | A finished job's result plot (confusion matrix, PR/F1 curves, results.png) from `val/`, `test/` or `train/`; listed in `GET /jobs/{id}/monitor` → `plots` |
| `GET /jobs/{job_id}/monitor` | Job status + process info + live training progress |
| `GET /jobs/{job_id}/logs?offset=&max_bytes=` | Incremental worker log (tail with `next_offset`) |
| `GET /models/available`, `GET /system/status` | Weights to start from; GPU/RAM/disk snapshot |

## API Endpoints

### `POST /train_roboflow_data` — Submit a training job (dataset from Roboflow)

Accepts a JSON body and enqueues the job. `job_name` is sent as a query parameter. Returns immediately with a `job_id` and `job_name`; the worker downloads the dataset from Roboflow before training.

```bash
curl -X POST "http://localhost:1234/train_roboflow_data?job_name=my_logo_v1" \
  -H "Content-Type: application/json" \
  -d '{
    "roboflow": {
      "api_key": "YOUR_ROBOFLOW_API_KEY"
    },
    "training": {
      "epochs": 100,
      "batch_size": 4,
      "device": "cuda"
    }
  }'
```

Only `roboflow.api_key` is required. If `job_name` is omitted, a timestamp-based name is generated automatically (e.g. `job_20260421_143000`). Pass `output_path` (query param) to store the trained model + evaluation results under `{output_path}/{job_name}/` instead of `models/{job_name}/`.

Response (`202 Accepted`):

```json
{
  "job_id": "my_logo_v1",
  "job_name": "my_logo_v1",
  "status": "queued",
  "message": "Training job 'my_logo_v1' submitted to queue.",
  "position": 1
}
```

> `job_id` is the same as `job_name` — uniqueness is enforced, so you can use the human-readable name in every endpoint below.

### `POST /train_local_data` — Submit a training job (already-preprocessed dataset)

Trains **in place** on a dataset built by `POST /preprocess_data` (or any directory with a standard `data.yaml` — see [Dataset Formats](#dataset-formats)) — no download, no copying. `job_name`, `dataset_path`, and `output_path` are all query parameters.

```bash
curl -X POST "http://localhost:1234/train_local_data?job_name=my_logo_v1&dataset_path=/data/my_dataset&output_path=/data/my_model" \
  -H "Content-Type: application/json" \
  -d '{
    "training": {
      "epochs": 100,
      "batch_size": 4,
      "device": "cuda"
    }
  }'
```

`dataset_path` points at the preprocessed dataset to train on. `output_path` is optional — a `{job_name}/` subfolder under it stores the trained model + evaluation results, so `models/{job_name}/` is used if omitted. The dataset is validated before the job is queued: `404` if `dataset_path` has no `data.yaml`, `400` if it (or `output_path`) is malformed, `409` if a trained model already exists at the resolved output location. Response shape is the same `202 Accepted` job response as above.

### `GET /jobs/{job_id}` — Check job status

```bash
curl http://localhost:1234/jobs/my_logo_v1
```

Response:

```json
{
  "job_id": "my_logo_v1",
  "job_name": "my_logo_v1",
  "status": "finished",
  "message": "Job finished",
  "created_at": "2026-04-21T10:00:00",
  "started_at": "2026-04-21T10:00:05",
  "ended_at": "2026-04-21T12:30:00",
  "result": {
    "job_name": "my_logo_v1",
    "model_dir": "models/my_logo_v1",
    "dataset_dir": "dataset/my_logo_v1",
    "epochs": 100,
    "device": "cuda",
    "mAP50": 0.8923,
    "mAP50_95": 0.7145
  },
  "error": null
}
```

`test_mAP50` / `test_mAP50_95` are added to `result` automatically when the dataset's `data.yaml` defines a `test` split — see [Training Pipeline](#training-pipeline).

Status values: `queued`, `started`, `finished`, `failed`, `canceled`.

### `DELETE /jobs/{job_id}` — Cancel a job

Only cancels a job the API still has in memory and that hasn't finished yet (`queued` or `started`) — `400` if it's already `finished`/`failed`/`canceled`, `404` if the job isn't tracked (never submitted, or the API restarted since).

```bash
curl -X DELETE http://localhost:1234/jobs/my_logo_v1
```

### `DELETE /jobs/{job_id}/project` — Delete a project

Deletes the job's output folder (`models/{job_name}/` or `{output_path}/{job_name}/`: weights, plots) and `logs/jobs/{job_id}/`, and forgets the job. `409` while the job is `queued`/`started` unless `?cancel=true` (then it is canceled first). The dataset is never touched.

```bash
curl -X DELETE "http://localhost:1234/jobs/my_logo_v1/project?cancel=true"
```

### `GET /queue` — View queue status

```bash
curl http://localhost:1234/queue
```

### `POST /preprocess_data` — Build or update a dataset from raw label exports

Builds (or incrementally updates) a trainable dataset at `output_path` from raw label exports at `raw_path`. This is the step that turns your labeling-tool output into something `/train_local_data` can consume — see [Dataset Formats](#dataset-formats) for the expected `raw_path` layout and exactly how the incremental behavior works.

```bash
curl -X POST -G "http://localhost:1234/preprocess_data" \
  --data-urlencode "raw_path=/data/raw_labels" \
  --data-urlencode "output_path=/data/my_dataset" \
  --data-urlencode "val_ratio=0.2" \
  --data-urlencode "test_ratio=0.1"
```

Response:

```json
{
  "data_yaml": "/data/my_dataset/data.yaml",
  "root": "/data/my_dataset",
  "num_classes": 3,
  "class_names": ["cat", "dog", "bird"],
  "splits": {
    "train": {"image_dir": "...", "label_dir": "...", "num_images": 70, "num_missing_labels": 0, "missing_labels_sample": []},
    "val":   {"image_dir": "...", "label_dir": "...", "num_images": 20, "num_missing_labels": 0, "missing_labels_sample": []},
    "test":  {"image_dir": "...", "label_dir": "...", "num_images": 10, "num_missing_labels": 0, "missing_labels_sample": []}
  },
  "added": {
    "sources": ["label3"],
    "train": 8, "val": 2, "test": 0,
    "new_classes": ["bird"],
    "skipped_no_label": []
  }
}
```

`added` describes only what changed in *this* call — which source folders had new images, how many went to each split, any newly-introduced class names, and any images that had no matching label file (and so weren't included). Calling this again with the same `raw_path`/`output_path` and nothing new added is a no-op (`added` comes back all-empty/zero).

`404` if `raw_path` doesn't exist or contains no recognizable source; `400` on validation errors (e.g. `val_ratio + test_ratio >= 1`, or a label referencing a class index with no matching name).

### `GET /health` — Health check

```bash
curl http://localhost:1234/health
```

## Request Body Reference

`roboflow` is only part of the `/train_roboflow_data` body (only `roboflow.api_key` is required there); `/train_local_data` accepts `training` only. Everything in `training` has defaults.

| Section | Field | Type | Default | Description |
|---------|-------|------|---------|-------------|
| **roboflow** (`/train_roboflow_data` only) | `api_key` | string | — | Roboflow API key (required) |
| | `workspace` | string | `jakapong-workspace` | Roboflow workspace name |
| | `project_name` | string | `logo-detection-project-iihu1` | Roboflow project name |
| | `version` | int | `1` | Dataset version |
| | `dataset_format` | string | `yolov8` | Export format |
| **training** | `model` | string | `yolov8m.pt` | Pretrained model weights |
| | `epochs` | int | `100` | Training epochs |
| | `img_size` | int | `640` | Input image size |
| | `batch_size` | int | `4` | Batch size |
| | `patience` | int | `60` | Early stopping patience |
| | `optimizer` | string | `AdamW` | Optimizer |
| | `lr0` | float | `0.005` | Initial learning rate |
| | `scale` | float | `0.4` | Scale augmentation |
| | `mosaic` | float | `1.0` | Mosaic augmentation |
| | `mixup` | float | `0.2` | MixUp augmentation |
| | `copy_paste` | float | `0.1` | Copy-paste augmentation |
| | `hsv_h` | float | `0.015` | Hue shift (± fraction of the colour wheel, max 0.5). Raise to ~0.4 when one class appears in many colours; `0` when classes differ only by colour |
| | `hsv_s` | float | `0.7` | Saturation change (± fraction) |
| | `hsv_v` | float | `0.4` | Brightness change (± fraction) |
| | `fliplr` | float | `0.5` | Left-right flip probability — use `0` for logos with text |
| | `plots` | bool | `true` | Save training plots |
| | `cache` | bool | `true` | Cache images in RAM |
| | `device` | string | `cpu` | Device: `cpu`, `cuda`, `cuda:0`, `cuda:1` |
| — | `job_name` | query param | auto-generated for `/train_roboflow_data`, required for `/train_local_data` | Model output folder name (used when `output_path` is omitted) |
| — | `dataset_path` | query param | required for `/train_local_data` only | Filesystem path to a preprocessed dataset (see [Dataset Formats](#dataset-formats)) |
| — | `output_path` | query param | optional for both training endpoints | Filesystem path under which a `{job_name}/` folder stores the trained model + evaluation results; defaults to `models/{job_name}/` |

## Dataset Formats

There are two dataset shapes in this system: the **raw** layout you hand to `POST /preprocess_data`, and the **standard** layout it produces (and that `/train_local_data` trains on).

### Raw layout (input to `/preprocess_data`)

`raw_path` is either:
- **a single source** — one `images/` folder plus a `labels/` or `label/` folder, directly under `raw_path`, or
- **a folder of sources** — several of the above as immediate subdirectories, e.g.:
  ```
  raw_path/
    label1/images/, label1/label/, label1/classes.txt, label1/notes.json
    label2/images/, label2/label/, label2/classes.txt, label2/notes.json
    ...
  ```

This is the layout produced by many labeling tools (e.g. LabelImg-style exports). Each source needs its own class names, found in priority order (each searched recursively within that source): a `data.yaml`'s `names`, a `classes.txt` (one name per line, index = line number), or a `notes.json`'s `categories` key (a plain list of name strings, or COCO-style `{"id": int, "name": str}` objects sorted by `id`).

**Merging multiple sources.** Class names are unioned across sources into one list (first-seen order); a source's own label indices are remapped to match. So `label1` with `[cat, dog]` and `label2` with `[dog, bird]` produce a merged `[cat, dog, bird]`, with `label2`'s labels rewritten so `dog`/`bird` point at the right indices.

**Splitting.** Each source's images are split into train/val/test independently (`val_ratio`/`test_ratio` fractions, remainder to train) — so a small source can't be accidentally swept entirely into one split by chance, the way one global shuffle might.

**Incremental re-runs.** `output_path` tracks which raw images it has already incorporated (a small `.preprocess_state.json` file). Re-running `/preprocess_data` with the same `raw_path`/`output_path` — after adding a new source folder, or new images to an existing one — only processes what's new: existing train/val/test assignments are left untouched, and only the new images get split in (per-source, as above) and appended. Nothing under `raw_path` is ever modified; images are **symlinked** into `output_path` where possible (not copied) — falling back to real copies if `output_path`'s filesystem doesn't support symlinks (e.g. many CIFS/SMB mounts) — and only their remapped label files are otherwise written there.

### Standard layout (output of `/preprocess_data`, input to `/train_local_data`)

A `data.yaml` (searched for directly at the given path, then recursively in subdirectories) with `names` (a list, or a `{index: name}` dict) and a `train` split (`val`/`test` optional). Each split value can be a directory (walked recursively for images) or a manifest `.txt` file listing image paths one per line. Label files are located the same way ultralytics does — the last `/images/` segment in an image's path is swapped for `/labels/`, then the extension becomes `.txt`. This is exactly what `/preprocess_data` builds at `output_path` (`output_path/{train,val,test}/images/` + `.../labels/`).

> **Caveat:** `YOLOTrainBackend.cleanup_dataset()` deletes `dataset_dir` outright. It isn't called anywhere today, but if it's ever wired up, calling it on a preprocessed `output_path` would delete the symlink farm (harmless — raw images are untouched) but also the state file, losing incremental-update history.

## Training Pipeline

`/train_roboflow_data` jobs execute three steps in sequence; `/train_local_data` jobs skip the download step:

1. **Download** (roboflow only) — Fetches the dataset from Roboflow into `dataset/{job_name}/`.
2. **Train** — Fine-tunes the YOLOv8 model. Weights are saved to `{model_dir}/train/weights/` (`best.pt`, `last.pt`), and `best.pt` is copied to `{model_dir}/{job_name}.pt` (also returned as `result.weights`).
3. **Evaluate** — Runs validation against the `val` split, saving plots/results to `{model_dir}/val/`, and returns `mAP50`/`mAP50_95`. If the dataset's `data.yaml` also defines a `test` split, a second pass runs against it, saving to `{model_dir}/test/` and adding `test_mAP50`/`test_mAP50_95` to the result.

`{model_dir}` is `{output_path}/{job_name}/` if you passed `output_path`, or `models/{job_name}/` if you didn't — always scoped to the job, even when several jobs share one `output_path`. Job results and status are kept in memory for the lifetime of the API process; trained models and evaluation results persist on disk under `{model_dir}`. Datasets persist wherever they live — `dataset/{job_name}/` for Roboflow downloads, or whatever `dataset_path` was given for local jobs.
