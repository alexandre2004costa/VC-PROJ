# 8-Ball Pool Computer Vision Project

This repository contains the code used for the 8-ball pool computer vision project. It covers:

- `Task 1`: classical / hybrid ball detection and family assignment
- `Task 2`: deep-learning ball counting
- `Task 3.1`: ball detection + class prediction
- `Task 3.2`: table-state retrieval under viewpoint changes

The current repo is organized so that the root contains the main pipeline files, while auxiliary training code, experiments, and archived alternatives live in `support/`.

## Project Layout

### Main scripts and notebook

- `task1.py`
  Main Task 1 pipeline. Includes table detection, ball candidate extraction, ball-family reasoning, debug image generation, evaluation modes, and JSON export.

- `task2.py`
  Main Task 2 pipeline. Trains CNN/regression models for counting, evaluates architectures, and runs inference over the assignment JSON format. The default prediction path writes `output/output_task2.json`.

- `task3_notebook.ipynb`
  Main Task 3 notebook. Covers both:
  - `Task 3.1`: multiclass detection and two-stage detection/classification
  - `Task 3.2`: qualitative + quantitative table-state retrieval

- `task3_utils.py`
  Shared utilities for Task 3. Contains dataset loading, YOLO export helpers, evaluation functions, top-view warping support, and retrieval descriptors.

- `task3_retrieval.py`
  Standalone retrieval baseline based on canonical top-view warping and appearance descriptors.

- `task3_retrieval_eval.py`
  Quantitative retrieval comparison script. Compares:
  - appearance-only top-view retrieval
  - layout/coordinate retrieval built from the final Task 3.1 multiclass detector

- `requirements.txt`
  Python dependencies used by the main project code.

- `yolov8s.pt`
  Base YOLO checkpoint used by the Task 3 notebook and related experiments.

### Main folders

- `train/`
  Main image dataset used by the current Task 3 experiments and split generation.

- `new/`
  Additional Roboflow export used in some Task 1 evaluation runs.

- `example_json/`
  Example JSON input/output structure for the assignment format.

- `output/`
  Runtime outputs, trained checkpoints, retrieval strips, top-view images, and intermediate datasets created by the code.

- `eval_output/`
  Evaluation artifacts and quantitative result folders.

- `support/`
  Archived alternatives, training scripts, experiment scripts, cluster launch files, and older models.

## Quick Start

From the project root:

```powershell
cd C:\Users\filip\OneDrive\Desktop\M.IA\VC\VC-PROJ
```

Create and activate a virtual environment if needed:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## How To Run

### Task 1

Run the default assignment-style pipeline:

```powershell
.\venv\Scripts\python.exe -X utf8 task1.py
```

This reads `example_json/input.json` and writes `output/output.json`.

Run Task 1 explicitly on a folder:

```powershell
.\venv\Scripts\python.exe -X utf8 task1.py development_set --debug-dir output/ball_number_debug --top-view-dir output/top_views --output-json output/ball_numbers.json
```

Run detailed evaluation:

```powershell
.\venv\Scripts\python.exe -X utf8 task1.py eval --images-dir development_set --coco-json new/_annotations.coco.json --debug-dir eval_output/ball_number_eval_development --iou-threshold 0.3
```

Run professor-style metrics:

```powershell
.\venv\Scripts\python.exe -X utf8 task1.py professor-metrics --images-dir development_set --coco-json new/_annotations.coco.json --debug-dir eval_output/professor_metrics_development --iou-threshold 0.3 --compare-baseline
```

### Task 2

Train a counting model:

```powershell
.\venv\Scripts\python.exe -X utf8 task2.py train --architecture hybrid_cnn --epochs 20 --output output/task2/hybrid_cnn_ball_count.pt
```

Run default inference:

```powershell
.\venv\Scripts\python.exe -X utf8 task2.py
```

This reads `example_json/input.json`, loads `output/task2/hybrid_cnn_ball_count.pt`, and writes `output/output_task2.json`.

Evaluate multiple architectures:

```powershell
.\venv\Scripts\python.exe -X utf8 task2.py eval --architecture all
```

### Task 3

Open and run:

- `task3_notebook.ipynb`

Standalone retrieval baseline:

```powershell
.\venv\Scripts\python.exe -X utf8 task3_retrieval.py
```

Quantitative retrieval comparison:

```powershell
.\venv\Scripts\python.exe -X utf8 task3_retrieval_eval.py
```

## What Each Main File Contains

### `task1.py`

Contains:

- table/felt localization
- geometric preprocessing
- classical ball segmentation
- family/number reasoning
- JSON export
- evaluation modes
- debug-image generation

Useful modes:

- `python task1.py`
- `python task1.py eval ...`
- `python task1.py professor-metrics ...`

### `task2.py`

Contains:

- dataset loading from COCO annotations
- counting label generation
- table-region cropping
- multiple CNN / regression architectures
- training, evaluation, and prediction modes
- submission JSON export

Architectures currently implemented:

- `tiny_cnn`
- `deep_cnn`
- `hybrid_cnn`
- `resnet18_global`

Important note:

- `Dot` annotations are ignored for counting, because they are table markings rather than balls.

### `task3_notebook.ipynb`

Contains:

- train/validation split construction from `train/`
- multiclass YOLO training/evaluation
- two-stage Hunter + Inspector pipeline
- per-class metrics and comparison tables
- retrieval with top-view normalization
- retrieval examples and quantitative comparison

### `task3_utils.py`

Contains reusable building blocks for:

- COCO parsing
- YOLO dataset export
- detection evaluation
- retrieval index construction
- top-view descriptor construction
- layout-based descriptor construction

### `task3_retrieval_eval.py`

Contains the final quantitative retrieval comparison used to support Task 3.2 methodology:

- appearance descriptor in top-view
- layout/coordinate descriptor from final Task 3.1 detector
- comparison against a ground-truth layout-based reference ranking

## Current Result Summary

### Task 1: current classical pipeline on `development_set`

Using `task1.py eval` with `--iou-threshold 0.3`:

| Metric | Value |
| --- | ---: |
| Localization Precision | 0.985 |
| Localization Recall | 0.925 |
| Localization F1 | 0.954 |
| Family Precision | 0.924 |
| Family Recall | 0.868 |
| Family F1 | 0.895 |

Professor-style metrics:

| Metric | Value |
| --- | ---: |
| Ball Count MAE | 0.8400 |
| Ball Count Accuracy | 0.3800 |
| BBox Detection IoU | 0.7565 |
| Average Undetected Balls | 7.80% |
| Average Correctly Classified Balls | 85.69% |
| Average Incorrectly Classified Balls | 6.51% |

### Task 1: stronger hybrid pipeline explored in the repo

The repo also contains stronger YOLO + ResNet18-based alternatives explored during development. One of these hybrid pipelines achieved:

| Metric | Value |
| --- | ---: |
| Ball Count MAE | 0.0600 |
| Ball Count Accuracy | 96.00% |
| BBox Detection IoU | 0.8983 |
| Average Correctly Classified Balls | 98.97% |

These alternatives were kept under `support/alt_pipelines/` and related support code.

### Task 2: counting

Quick architecture comparison from the current repo history:

| Model | MAE |
| --- | ---: |
| `tiny_cnn` | 3.00 |
| `deep_cnn` | 3.07 |
| `hybrid_cnn` | 2.92 |
| `ResNet18` global regressor | **0.40** |

Interpretation:

- small custom CNNs underperform
- using a stronger pretrained global backbone is much more effective
- label cleaning (`Dot` removal) was essential

### Task 3.1: detection and classification

Results from `task3_notebook.ipynb` on the shared 198/49 split:

| Architecture | Localization F1 | Strict Class F1 | Ball Count MAE | Within 1 Ball |
| --- | ---: | ---: | ---: | ---: |
| Single multiclass YOLO | 0.9743 | **0.9670** | 0.4898 | 0.9388 |
| Two-stage Hunter + Inspector | **0.9790** | 0.9608 | **0.3061** | 0.9388 |

Per-class F1 for the multiclass YOLO:

| Class | F1 |
| --- | ---: |
| Black | 0.9670 |
| Cue | 0.9895 |
| Solid | 0.9677 |
| Striped | 0.9613 |

### Task 3.2: retrieval

Final quantitative comparison from `eval_output/task3_retrieval_quantitative/retrieval_metrics.json`:

| Retrieval Method | Best-ref Hit@1 | Best-ref Hit@5 | Top-5 Overlap |
| --- | ---: | ---: | ---: |
| Appearance top-view descriptor | 0.0816 | 0.2041 | 0.1306 |
| Task 3.1 multiclass layout descriptor | **0.5306** | **0.7755** | **0.4939** |

Interpretation:

- top-view warping helps reduce viewpoint bias
- appearance-only retrieval is not sufficient
- retrieval based on predicted ball positions + classes is much closer to the intended notion of table-state similarity

## Important Output Files And Folders

### Root output files

- `output/output.json`
  Default Task 1 JSON output.

- `output/output_task2.json`
  Default Task 2 JSON output. Each entry contains only:
  - `image_path`
  - `num_balls`

### Task 1 outputs

- `output/ball_number_debug/`
  Final Task 1 debug visualizations.

- `output/top_views/`
  Warped top-view images generated from Task 1 geometry.

- `eval_output/ball_number_eval_development/`
  Detailed Task 1 evaluation overlays and masks.

- `eval_output/professor_metrics_development/`
  Debug artifacts for professor-style metrics.

### Task 2 outputs

- `output/task2/`
  Task 2 checkpoints and experiment artifacts.

- `output/task2/hybrid_cnn_ball_count.pt`
  Default checkpoint currently used by `task2.py`.

- `output/task2/experiments/`
  Saved JSON/CSV experiment summaries for architecture sweeps.

### Task 3 outputs

- `output/task3_1_multiclass_dataset/`
  Generated YOLO-format dataset used by the notebook for Task 3.1.

- `output/task3_runs/`
  Trained Task 3 detector checkpoints.

- `output/task3_overlays/`
  Qualitative detection overlays.

- `output/task3_2_retrieval/`
  Cached top-view retrieval assets.

- `output/task3_2_overlays/`
  Sample retrieval strips produced from notebook runs.

- `eval_output/task3_retrieval_quantitative/`
  Final quantitative retrieval comparison outputs.

## Notebooks And Experiments

### Main notebook

- `task3_notebook.ipynb`
  The central notebook for Task 3. If someone wants to understand the final Task 3 methodology, this is the first file to open.

### Support experiments

In `support/experiments/`:

- `run_experiments.py`
  Runs Task 2 architecture sweeps and stores aggregate results.

- `sweep_confidence.py`
  Confidence-threshold analysis script.

- `visualiza_task2.py`
  Visual inference / qualitative Task 2 inspection script.

- `finetune_classifier.py`
  Auxiliary classifier fine-tuning utilities.

- `extrai_crops.py`
  Crop extraction helper for ball classifier experiments.

- `unifica_dados.py`
  Dataset merging / preparation helper.

### Support training scripts

In `support/training/`:

- `train_phase1_yolo.py`
  YOLO training for the detector stage.

- `train_phase2_class.py`
  ResNet-based crop classifier training.

- `train_task2_cnn.py`
  Standalone Task 2 training script.

- `train_yolo_cluster.py`
  Cluster-oriented YOLO training entry point.

- `jepa_model.py`, `jepa_task2.py`, `train_jepa.py`
  JEPA-related exploratory code.

### Archived alternative pipelines

In `support/alt_pipelines/`:

- `task1_ultimate.py`
  Archived stronger hybrid Task 1-style pipeline.

- `task1_yolo_hybrid.py`
  Archived YOLO-assisted Task 1 alternative.

### Cluster helpers

In `support/cluster/`:

- `run_yolo.sh`
- `run_task2.sh`
- `slurm_*.log`

These are cluster launch scripts and old SLURM logs used during training.

## Notes

- The root files are the most important ones to read first.
- `support/` contains useful context, but much of it is exploratory or archived.
- The strongest current Task 3.2 story in this repo is the layout-based retrieval using the final Task 3.1 detector outputs.
- The most important practical fix for Task 2 was excluding `Dot` from the count target.
