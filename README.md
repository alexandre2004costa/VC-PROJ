# 8-Ball Pool Detection and Classification

Classical computer vision project for detecting billiard balls in 8-ball pool images and assigning each detected ball to a number/family.

The current pipeline detects the table, segments ball candidates, filters/splits contours, extracts handcrafted color features from each ball ROI, assigns ball identities, and evaluates the output against COCO-style annotations.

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

Run the self-contained detector/classifier on the development set:

```powershell
.\venv\Scripts\python.exe -X utf8 task1.py development_set --debug-dir output/ball_number_debug --top-view-dir output/top_views --output-json output/ball_numbers.json
```

Run exactly in the task/example-JSON style:

```powershell
.\venv\Scripts\python.exe -X utf8 task1.py
```

By default this reads `example_json/input.json` and writes `output/output.json`.

Run the Task 2 deep-learning counter:

```powershell
.\venv\Scripts\python.exe -X utf8 task2.py train --architecture hybrid_cnn --epochs 20 --output output/task2/hybrid_cnn_ball_count.pt
.\venv\Scripts\python.exe -X utf8 task2.py
```

By default `task2.py` reads `example_json/input.json`, loads `output/task2/hybrid_cnn_ball_count.pt`, and writes `output/output_task2.json`.

Run the detailed number/family evaluation:

```powershell
.\venv\Scripts\python.exe -X utf8 task1.py eval --images-dir development_set --coco-json new/_annotations.coco.json --debug-dir eval_output/ball_number_eval_development --iou-threshold 0.3
```

Run the professor-style metrics:

```powershell
.\venv\Scripts\python.exe -X utf8 task1.py professor-metrics --images-dir development_set --coco-json new/_annotations.coco.json --debug-dir eval_output/professor_metrics_development --iou-threshold 0.3 --compare-baseline
```

Run the Supreme Task 1 Pipeline (YOLOv8 + ResNet18):
```powershell
.\venv\Scripts\python.exe -X utf8 task1_ultimate.py
```

Run the Task 2 Global Counting Regressor (Visual Inference):
```powershell
.\venv\Scripts\python.exe -X utf8 visualiza_task2.py
```

Run the Task 3 Deep Visual Table Retrieval (Feature Extraction):
```powershell
.\venv\Scripts\python.exe -X utf8 task3_retrieval.py
```

## Main Outputs

- `output/ball_numbers.json`: predictions produced by `task1.py`.
- `output/top_views/`: one top-view image per input image, using the original image stem as filename.
- `output/ball_number_debug/`: images with final numbered detections.
- `eval_output/ball_number_eval_development/`: evaluation overlays, masks, and debug images for the development set.
- `eval_output/professor_metrics_development/`: debug images generated while computing professor-style metrics.

- `eval_output/ultimate_pipeline/`: Output of the Two-Stage Hybrid Pipeline (YOLO + ResNet18).
- `eval_output/task2_cnn_visual/`: Side-by-side inference images comparing GT total count vs. global CNN predictions.
- `eval_output/task3_retrieval_deep/`: Side-by-side visual validation of the Deep Retrieval task (Test image vs. Nearest Neighbor from another video source).

## Current Development-Set Results

Evaluation was run with `--iou-threshold 0.3` on `development_set` using `new/_annotations.coco.json`.

Metrics

| Metric | Value |
| --- | ---: |
| GT balls | 560 |
| Predicted balls | 526 |
| Correctly localized balls | 518 |
| Localization false positives | 8 |
| Missed localizations | 42 |
| Localization precision | 0.985 |
| Localization recall | 0.925 |
| Localization F1 | 0.954 |
| Correct family detections | 486 |
| Family type mismatches | 32 |
| Family precision | 0.924 |
| Family recall | 0.868 |
| Family F1 | 0.895 |
| Invalid numbers | 11 |
| Duplicate numbers | 0 |

Professor metrics

| Metric | Value |
| --- | ---: |
| Ball Count MAE | 0.8400 |
| Ball Count Accuracy | 0.3800 |
| BBox Detection IoU | 0.7565 |
| Average undetected balls | 7.80% |
| Average correctly classified balls | 85.69% |
| Average incorrectly classified balls | 6.51% |

## New Pipeline Results (Development Set)

Evaluation was run using the **Two-Stage Hybrid Pipeline (YOLOv8m + ResNet18)** with the optimized Confidence Threshold of `0.79`.

### Task 1: Professor Metrics Comparison

| Metric | Current Pipeline | Baseline | Delta | Status |
| :--- | ---: | ---: | ---: | :--- |
| **Ball Count MAE** | **0.0600** | 8.9400 | -8.8800 | 🏆 Supreme |
| **Ball Count Accuracy** | **96.00%** | 10.00% | +86.00% | 🏆 Supreme |
| **BBox Detection IoU** | **0.8983** | 0.3566 | +0.5417 | 🏆 Supreme |
| Average undetected balls | 0.39% | 47.62% | -47.23% | Better |
| Average correctly classified | **98.97%** | 6.71% | +92.26% | Better |
| Average incorrectly classified | 0.64% | 45.67% | -45.03% | Better |

### Task 2: Global CNN Regression Metrics

Model: `ResNet18` (Feature Regression) trained on the 630 unified dataset images (preventing the "Dots" GIGO issue).

| Architecture | Metric | Value |
| :--- | :--- | ---: |
| Old Hybrid (`task1` count + CNN) | MAE | 2.92 balls |
| **New ResNet18 (Global Vision)** | **MAE** | **0.40 balls** |


## File Map

### Main Pipeline

- `task1.py`: self-contained final submission file. It includes view classification, table detection, ball segmentation, ROI feature extraction, ball-number classification, consistency assignment, JSON output, and debug image generation.
- `task2.py`: self-contained PyTorch counting pipeline for Task 2. It trains from COCO annotations, crops the felt/table region, can reuse cached `task1` detector counts as an extra feature, predicts the total number of visible balls, and exports results in JSON format.

### Built-In Modes

- `python task1.py`: default submission run; reads `example_json/input.json` and writes `output/output.json`.
- `python task1.py run ...`: explicit submission mode with optional image/folder inputs.
- `python task1.py eval ...`: detailed localization and number-derived family evaluation.
- `python task1.py professor-metrics ...`: professor-style metric report.
- `python task2.py train ...`: train one CNN architecture and save a checkpoint.
- `python task2.py eval ...`: compare `tiny_cnn` and `deep_cnn` on a validation split.
- `python task2.py predict ...` or `python task2.py`: run inference for an input JSON list.


### Cluster / Deep Learning Pipeline
- `unifica_dados.py`: Cleans and merges multiple datasets into a unified YOLO-format dataset to fix original label noise.
- `train_phase2_class.py`: Trains a ResNet18 classifier on YOLO bounding box crops.
- `train_task2_cnn.py`: Trains a ResNet18 regressor on the entire table image for global ball counting.
- `sweep_confidence.py`: Runs a hyperparameter sweep to find the exact YOLO confidence threshold that minimizes counting errors.
- `task1_ultimate.py`: The final Two-Stage Pipeline (YOLOv8 Hunter + ResNet18 Inspector) that achieves near-perfect metrics.
- `task3_retrieval.py`: Uses a truncated ResNet18 to extract 512-dimensional visual features and retrieves the most similar table state using Cosine Distance, implementing a strict cross-video filter to prevent adjacent frame leakage.

## Deep Learning Evolution & Results
To improve upon the baseline CV metrics, we deployed a Deep Learning pipeline utilizing the NVIDIA L40S cluster:

**Task 1 (YOLOv8 + ResNet18 Hybrid):**
A hyperparameter sweep determined an optimal confidence threshold (0.79), driving the Ball Count MAE down to **0.06** and boosting correct classification to **98.97%**.

**Task 2 (Global Counting Regressor):**
After fixing label noise ("GIGO" issue where wooden table dots were annotated as balls), a ResNet18 trained globally on the table achieved a **MAE of 0.40 balls**.

**Task 3 (Table Retrieval):**
Implemented Deep Feature Extraction using a ResNet18 to create a 512-dimensional visual footprint per table. A Cross-Video Source Exclusion filter was built to prevent adjacent-frame Data Leakage, ensuring true semantic similarity matching.


## Task 2 Snapshot

Task 2 was implemented as a deep-learning counting model using PyTorch and OpenCV only.

Important label fix: the COCO file also contains `Dot` annotations. These are extra markings, not extra balls, so Task 2 counts only `Black`, `Cue`, `Solid`, and `Striped`.

Validation split comparison (`development_set`, seed 42, 20% validation, quick CPU run):

| Architecture | MAE | RMSE | Rounded MAE | Exact Accuracy | Within +/- 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tiny_cnn` | 3.00 | 3.70 | 2.86 | 0.14 | 0.29 |
| `deep_cnn` | 3.07 | 3.60 | 3.07 | 0.07 | 0.21 |
| `hybrid_cnn` (`task1` count + CNN) | 2.92 | 3.72 | 2.93 | 0.07 | 0.29 |

The saved default checkpoint uses `hybrid_cnn` because it achieved the best validation MAE in the latest full run.

## Data Folders

- `development_set/`: images used for the current development evaluation.
- `example_json/`: example JSON input/output structure for the original task format.
- `output/`: default runtime output folder.

## How the Pipeline Works

1. `task1.py` collects input images.
2. For each image, it calls its bundled `process_image` localization function.
3. `process_image` estimates the table/carpet region with the bundled table detector.
4. The bundled ball detector segments non-felt regions inside the table, filters candidates with perspective-aware size checks, and tries to split merged blobs.
5. The final classifier crops each detected ball and extracts HSV/brightness features from circular masks.
6. Cue and black balls are handled with brightness/darkness guards.
7. The remaining balls are classified as solid/striped and matched to color templates.
8. A final consistency pass avoids duplicate assigned numbers where possible.

## Optional Dependencies

The main detector and evaluation scripts use the packages in `requirements.txt`.

The tuning scripts also require `optuna`. Install it only if you want to run:

```powershell
pip install optuna
```
