# 8-Ball Pool Vision

Reading a pool table from a single broadcast frame: finding and classifying the balls, counting them, and retrieving tables with a similar layout.

<p align="center">
  <img src="docs/media/hero.gif" alt="Animation of the classical pipeline on one frame: photo, table edges, warped top view, ball mask and 15 labelled balls" width="800">
</p>

## About

Group project for **Computer Vision (VC)** in the Master's in Artificial Intelligence at FEUP, University of Porto, built by three students between March and June 2026. It was delivered in two parts:

| Part | Task | Approach |
|---|---|---|
| 1 | **Task 1.** Locate and label every ball | Classical computer vision with OpenCV, no training |
| 2 | **Task 2.** Count the balls | Four CNN regressors compared with the classical detector |
| 2 | **Task 3.1.** Detect and classify the balls | One multiclass YOLOv8s against a two-stage YOLOv8s + ResNet18 |
| 2 | **Task 3.2.** Find the most similar table | Ball layout against image appearance, both on a warped top view |

Balls belong to four families: cue, black, solid and striped. More detail is in the [report](docs/report.pdf) and [slides](docs/slides.pdf), which cover part 2.

## Results

### Task 1: classical detector

Scored on the 50 images in `development_set/` with an IoU threshold of 0.3. The parameters were tuned on this same set, so expect lower scores on new images.

| Metric | Value |
|---|---:|
| Localization precision / recall / F1 | 0.992 / 0.925 / **0.957** |
| Family precision / recall / F1 | 0.931 / 0.868 / **0.898** |
| Ball-count mean absolute error (MAE) | 0.88 |
| Exact ball count | 36% of images |

Each ball also gets a number from 1 to 15 based on its colour. The dataset only annotates families, so **the numbers were never scored**, and similar colours do get swapped.

### Task 2: counting

<p align="center">
  <img src="docs/media/diagrams/counting-results.png" alt="Count error by model: classical detector 2.63, Tiny CNN 1.87, Hybrid CNN 1.57, Deep CNN 1.44, ResNet18 1.44" width="640">
</p>

ResNet18 was selected because it ties for the lowest error and does not need the classical detector at inference. The checkpoint in `submission/task2/` is the **Hybrid CNN**, which had the best exact-count accuracy (34.7%).

### Task 3.1: detection and classification

198 training and 49 validation images.

| Metric | Multiclass YOLOv8s | YOLOv8s + ResNet18 |
|---|---:|---:|
| Ball-count MAE | 0.490 | **0.306** |
| Localization F1 | 0.974 | **0.979** |
| Position + family F1 | **0.967** | 0.961 |

Confidence thresholds and checkpoints were chosen on the same 49 images, so these scores are slightly optimistic.

### Task 3.2: retrieval

<p align="center">
  <img src="docs/media/diagrams/retrieval-results.png" alt="Retrieval agreement for ball layout and appearance: Hit@1 0.53 and 0.08, Hit@5 0.78 and 0.20, top-5 overlap 0.49 and 0.13" width="640">
</p>

The reference ranking is built from the annotated ball positions, which favours the layout method by design. What it shows is that the detector's predicted positions are accurate enough to stand in for the annotations.

## Gallery

Task 1 output from three camera angles. Green is solid, yellow is striped.

<table>
  <tr>
    <td width="33%"><img src="docs/media/screenshots/01-diagonal-view.png" alt="Labelled balls on a table seen diagonally"><br><sub>Diagonal view</sub></td>
    <td width="33%"><img src="docs/media/screenshots/02-front-view.png" alt="Labelled balls on a table seen from the front"><br><sub>Front view</sub></td>
    <td width="33%"><img src="docs/media/screenshots/03-top-view.png" alt="Labelled balls on a table seen from above"><br><sub>Top view</sub></td>
  </tr>
  <tr>
    <td><img src="docs/media/screenshots/04-table-edges.png" alt="Detected table outline"><br><sub>Detected table edges</sub></td>
    <td><img src="docs/media/screenshots/05-warped-table.png" alt="Table warped to a top view"><br><sub>Perspective warp to a top view</sub></td>
    <td><img src="docs/media/screenshots/06-ball-mask.png" alt="Binary mask of everything that is not felt"><br><sub>Ball candidates before filtering</sub></td>
  </tr>
</table>

<p align="center">
  <img src="docs/media/screenshots/07-two-stage-detection.png" alt="Two-stage deep-learning detection with a family and confidence for each ball" width="640"><br>
  <sub>Task 3.1: two-stage YOLOv8s + ResNet18 detection (from the report)</sub>
</p>

## Tech stack and highlights

**Python, OpenCV, PyTorch, torchvision, Ultralytics YOLOv8, Optuna, NumPy, pandas**

- **Works from several camera angles.** The detector classifies the view as front, top or diagonal, then uses a table model suited to it.
- **Robust table edges.** It scans outwards from the felt for the rail boundary and fits lines with RANSAC.
- **Perspective-aware ball sizes.** Expected ball area depends on position on the table, which helps reject pocket fragments and split touching balls.
- **Automated tuning.** The stored Optuna studies held about 6,500 trials over the detection and classification parameters.
- **Like-for-like comparisons.** The counting models share one split, as do the two detectors.
- **Self-supervised experiment.** A SimCLR-style encoder learns to match a photo with its own top view, without labels.

## Architecture

<p align="center">
  <img src="docs/media/diagrams/pipeline.png" alt="The four task pipelines, from a broadcast frame to labelled balls, a ball count, boxes with classes, and similar tables" width="900">
</p>

```
task1.py                  Classical pipeline, evaluation and JSON export
task2.py                  Training and inference for the counting CNNs
task3_notebook.ipynb      Task 3 experiments, with saved outputs
task3_utils.py            Detection, top-view and layout helpers
task3_retrieval*.py       Contrastive retrieval and its evaluation
submission/task2/         Standalone counter with a trained checkpoint
development_set/, new/    50 evaluation images and their annotations
datasets/, train2*/       Parts of the Task 2 and 3 data
experiments/, support/    Tuning, diagnostics, training scripts and earlier variants
docs/                     Report, slides, media and portfolio metadata
```

## Build and run

Tested on macOS (Apple Silicon) with Python 3.12. Tasks 1 and 2 do not need a GPU.

```bash
python3.12 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

OpenCV must stay below version 5, which breaks the line detection in `task1.py`.

**Task 1** takes about 20 seconds for the 50 images:

```bash
# Detect the images listed in example_json/input.json
python task1.py

# Use your own images or folders
python task1.py run path/to/images --output-json output/result.json

# Reproduce the scores above
python task1.py eval
python task1.py professor-metrics
```

Predictions go to `output/output.json`. Each run also saves annotated images.

**Task 2**, with the included checkpoint:

```bash
cd submission/task2
python task2.py --cpu --input-json ../../example_json/input.json --output-json ../../output/output_task2.json
```

**Task 3** can be read but not rerun from this repository alone. The trained weights and the 247-image `train/` folder are not included. To retrain, export the 8-Ball Pool dataset below in COCO format to `train/` and run `task3_notebook.ipynb`, ideally on a CUDA GPU.

To rebuild the images in this README, run the two scripts in `docs/media/diagrams/src/` (`make_media.py` needs ffmpeg).

## Team

| Member | Main contributions |
|---|---|
| **Alexandre Costa** ([@alexandre2004costa](https://github.com/alexandre2004costa)) | Table detection and perspective warp, ball segmentation, parameter tuning, Task 2 experiments, Task 3 detection, report |
| **Filipa Geraldes** ([@filipag3raldes](https://github.com/filipag3raldes)) | Ball detection and family classification, evaluation metrics, first counting models, Task 3 retrieval, code structure |
| **Rafael Novais** | Parameter tuning, two-stage YOLO + ResNet18 approach, contrastive retrieval |

### Data

- [8-Ball Pool](https://universe.roboflow.com/bachelorthesis/8-ball-pool-l530o) on Roboflow Universe, CC BY 4.0: stills from broadcasts of professional championships. Used for all evaluation.
- [Pool Billiard](https://universe.roboflow.com/nidacorian-protonmail-com/pool-billiard) on Roboflow Universe, CC BY 4.0: 9-ball images used only as extra training data for Task 2.

## Links

- [Report (PDF)](docs/report.pdf)
- [Slides (PDF)](docs/slides.pdf)
