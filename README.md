# 8-Ball Pool Computer Vision Project

Repository for the computer vision coursework project on 8-ball pool. The root now contains only the main deliverable entry points; exploratory scripts, auxiliary training code, and archived alternatives live under `support/` or `experiments/`.

## Scope

- `Task 1`: classical / hybrid ball detection and family assignment
- `Task 2`: deep-learning ball counting
- `Task 3.1`: ball detection and class prediction
- `Task 3.2`: table-state retrieval under viewpoint changes

## Project Layout

### Main entry points

- `task1.py`
  Main Task 1 pipeline with table localization, ball detection, family reasoning, evaluation modes, and JSON export.

- `task2.py`
  Main Task 2 pipeline for training and running ball-count regressors.

- `task3_notebook.ipynb`
  Main notebook for Task 3. Covers multiclass detection, two-stage detection/classification, and retrieval experiments.

- `task3_utils.py`
  Shared Task 3 utilities for COCO parsing, YOLO export, evaluation, top-view caching, and retrieval descriptors.

- `task3_retrieval.py`
  Standalone contrastive retrieval baseline and retrieval-strip helper used by the quantitative evaluation script.

- `task3_retrieval_eval.py`
  Quantitative Task 3.2 comparison between appearance-only retrieval and layout-based retrieval.

### Main folders

- `datasets/`
  Source datasets, merged datasets, and classifier crops.

- `example_json/`
  Example assignment-style JSON input/output structure.

- `output/`
  Runtime outputs, checkpoints, cached top views, and generated intermediate assets.

- `eval_output/`
  Evaluation artifacts and qualitative / quantitative result folders.

- `support/`
  Auxiliary training scripts, support experiments, cluster launchers, and archived alternatives.

- `experiments/`
  Legacy diagnostics and tuning scripts kept for reference.

## Quick Start

```powershell
cd C:\Users\filip\OneDrive\Desktop\M.IA\VC\VC-PROJ
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## How To Run

### Task 1

Default assignment-style run:

```powershell
.\venv\Scripts\python.exe -X utf8 task1.py
```

Reads `example_json/input.json` and writes `output/output.json`.

Explicit folder run:

```powershell
.\venv\Scripts\python.exe -X utf8 task1.py development_set --debug-dir output/ball_number_debug --top-view-dir output/top_views --output-json output/ball_numbers.json
```

Detailed evaluation:

```powershell
.\venv\Scripts\python.exe -X utf8 task1.py eval --images-dir development_set --coco-json new/_annotations.coco.json --debug-dir eval_output/ball_number_eval_development --iou-threshold 0.3
```

Professor-style metrics:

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

Reads `example_json/input.json`, loads `output/task2/hybrid_cnn_ball_count.pt`, and writes `output/output_task2.json`.

Evaluate multiple architectures:

```powershell
.\venv\Scripts\python.exe -X utf8 task2.py eval --architecture all
```

### Task 3

Main notebook:

- `task3_notebook.ipynb`

Standalone contrastive retrieval baseline:

```powershell
.\venv\Scripts\python.exe -X utf8 task3_retrieval.py
```

Quantitative retrieval evaluation:

```powershell
.\venv\Scripts\python.exe -X utf8 task3_retrieval_eval.py
```

Alternative experiment using real Task 1 top views as positive pairs:

```powershell
.\venv\Scripts\python.exe -X utf8 support/experiments/task3_retrieval_real_topview.py --train --epochs 15
```

Behavior check for synthetic top-down queries:

```powershell
.\venv\Scripts\python.exe -X utf8 support/experiments/task3_behavior_lab.py
```

## Main Outputs

- `output/output.json`
  Default Task 1 JSON output.

- `output/output_task2.json`
  Default Task 2 JSON output.

- `output/top_views/`
  Task 1 warped table views.

- `output/task2/`
  Task 2 checkpoints and experiment artifacts.

- `output/task3_contrastive/`
  Saved contrastive encoder checkpoints.

- `output/task3_runs/`
  Trained Task 3 detector checkpoints.

- `eval_output/task3_retrieval_quantitative/`
  Final Task 3.2 quantitative comparison outputs.

## Support Scripts

### `support/experiments/`

- `visualize_task2.py`
  Qualitative Task 2 prediction viewer.

- `extract_crops.py`
  Ball-crop extraction helper for classifier experiments.

- `merge_datasets.py`
  Unified single-class YOLO dataset builder.

- `finetune_classifier.py`
  Auxiliary classifier fine-tuning utilities.

- `run_experiments.py`
  Task 2 experiment runner.

- `sweep_confidence.py`
  Confidence-threshold sweep script.

- `task3_retrieval_real_topview.py`
  Contrastive Task 3 retrieval experiment using Task 1 top views as positive pairs.

- `task3_behavior_lab.py`
  Retrieval sanity-check script comparing synthetic top-down queries against normal-view memory.

### `support/training/`

- `train_phase1_yolo.py`
  Detector-stage YOLO training.

- `train_phase2_class.py`
  Crop-classifier training.

- `train_task2_cnn.py`
  Standalone Task 2 training entry point.

- `train_yolo_cluster.py`
  Cluster-oriented YOLO launcher.

- `jepa_model.py`, `jepa_task2.py`, `train_jepa.py`
  JEPA-related exploratory training code.

### `support/alt_pipelines/`

- `task1_ultimate.py`
  Archived stronger hybrid Task 1 pipeline.

- `task1_yolo_hybrid.py`
  Archived YOLO-assisted Task 1 alternative.

### `support/cluster/`

- `run_yolo.sh`
- `run_task2.sh`
- `slurm_*.log`

## Notes

- Read the root files first if you want the final deliverable path.
- `support/` and `experiments/` contain useful context, but they are auxiliary or legacy code.
- The strongest current Task 3.2 result in this repository is the layout-based retrieval evaluated in `task3_retrieval_eval.py`.
