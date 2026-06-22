"""Utilities for Task 3 ball detection and table retrieval notebook.

This module keeps the notebook compact by bundling:
- COCO -> YOLO dataset export for single-class ball detection
- simple evaluation helpers for YOLO predictions
- top-view caching via the existing task1 table warp
- table-retrieval descriptors based on warped-table appearance
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np

from task1 import build_gui_consistent_warp


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BALL_CATEGORY_NAMES = {"Black", "Cue", "Solid", "Striped", "balls"}


@dataclass(frozen=True)
class ImageRecord:
    image_id: int
    file_name: str
    image_path: Path
    width: int
    height: int


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_coco_records(coco_json: Path, images_dir: Path) -> tuple[list[ImageRecord], dict[int, list[list[float]]]]:
    with coco_json.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    category_name_by_id = {int(cat["id"]): str(cat["name"]) for cat in payload["categories"]}
    valid_category_ids = {
        category_id for category_id, name in category_name_by_id.items() if name in BALL_CATEGORY_NAMES
    }

    boxes_by_image_id: dict[int, list[list[float]]] = {}
    for ann in payload["annotations"]:
        if int(ann["category_id"]) not in valid_category_ids:
            continue
        boxes_by_image_id.setdefault(int(ann["image_id"]), []).append([float(v) for v in ann["bbox"]])

    records: list[ImageRecord] = []
    for image_info in payload["images"]:
        image_path = images_dir / image_info["file_name"]
        if not image_path.exists():
            stem = Path(image_info["file_name"]).stem.split(".rf")[0]
            matches = sorted(images_dir.glob(f"{stem}*"))
            if matches:
                image_path = matches[0]
        if not image_path.exists():
            continue
        records.append(
            ImageRecord(
                image_id=int(image_info["id"]),
                file_name=str(image_info["file_name"]),
                image_path=image_path,
                width=int(image_info["width"]),
                height=int(image_info["height"]),
            )
        )

    return records, boxes_by_image_id


def coco_bbox_to_yolo(bbox: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    x, y, w, h = bbox
    cx = (x + w / 2.0) / width
    cy = (y + h / 2.0) / height
    nw = w / width
    nh = h / height
    return cx, cy, nw, nh


def export_split_to_yolo(
    records: list[ImageRecord],
    boxes_by_image_id: dict[int, list[list[float]]],
    image_out_dir: Path,
    label_out_dir: Path,
) -> int:
    ensure_dir(image_out_dir)
    ensure_dir(label_out_dir)
    count = 0
    for record in records:
        target_image = image_out_dir / record.image_path.name
        if not target_image.exists():
            target_image.write_bytes(record.image_path.read_bytes())

        label_lines = []
        for bbox in boxes_by_image_id.get(record.image_id, []):
            cx, cy, w, h = coco_bbox_to_yolo(bbox, record.width, record.height)
            label_lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        label_path = label_out_dir / f"{record.image_path.stem}.txt"
        label_path.write_text("\n".join(label_lines), encoding="utf-8")
        count += 1
    return count


def prepare_yolo_dataset(
    train_images_dir: Path,
    train_coco_json: Path,
    val_images_dir: Path,
    val_coco_json: Path,
    output_dir: Path,
) -> Path:
    train_records, train_boxes = load_coco_records(train_coco_json, train_images_dir)
    val_records, val_boxes = load_coco_records(val_coco_json, val_images_dir)

    export_split_to_yolo(
        train_records,
        train_boxes,
        output_dir / "images" / "train",
        output_dir / "labels" / "train",
    )
    export_split_to_yolo(
        val_records,
        val_boxes,
        output_dir / "images" / "val",
        output_dir / "labels" / "val",
    )

    dataset_yaml = output_dir / "dataset.yaml"
    dataset_yaml.write_text(
        "\n".join(
            [
                f"path: {output_dir.resolve().as_posix()}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: ball",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return dataset_yaml


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def coco_xywh_to_xyxy(box: list[float]) -> list[float]:
    x, y, w, h = box
    return [x, y, x + w, y + h]


def greedy_match(
    predictions: list[list[float]],
    targets: list[list[float]],
    iou_threshold: float = 0.5,
) -> tuple[int, int, int, list[float]]:
    if not predictions and not targets:
        return 0, 0, 0, []

    candidates: list[tuple[float, int, int]] = []
    for pred_idx, pred in enumerate(predictions):
        for target_idx, target in enumerate(targets):
            iou = compute_iou(pred, target)
            if iou >= iou_threshold:
                candidates.append((iou, pred_idx, target_idx))

    candidates.sort(reverse=True)
    used_preds: set[int] = set()
    used_targets: set[int] = set()
    matches: list[float] = []
    for iou, pred_idx, target_idx in candidates:
        if pred_idx in used_preds or target_idx in used_targets:
            continue
        used_preds.add(pred_idx)
        used_targets.add(target_idx)
        matches.append(iou)

    tp = len(matches)
    fp = max(0, len(predictions) - tp)
    fn = max(0, len(targets) - tp)
    return tp, fp, fn, matches


def evaluate_detection_predictions(
    predictions_by_name: dict[str, list[list[float]]],
    coco_json: Path,
    images_dir: Path,
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    records, boxes_by_image_id = load_coco_records(coco_json, images_dir)

    total_tp = 0
    total_fp = 0
    total_fn = 0
    matched_ious: list[float] = []
    image_exact = 0

    for record in records:
        targets = [coco_xywh_to_xyxy(box) for box in boxes_by_image_id.get(record.image_id, [])]
        preds = predictions_by_name.get(record.image_path.name, [])
        tp, fp, fn, ious = greedy_match(preds, targets, iou_threshold=iou_threshold)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        matched_ious.extend(ious)
        if fp == 0 and fn == 0:
            image_exact += 1

    precision = total_tp / max(1, total_tp + total_fp)
    recall = total_tp / max(1, total_tp + total_fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_iou": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "matched_boxes": float(total_tp),
        "false_positives": float(total_fp),
        "missed_boxes": float(total_fn),
        "image_exact_match": image_exact / max(1, len(records)),
    }


def run_yolo_predictions(model: Any, images_dir: Path, conf: float = 0.25) -> dict[str, list[list[float]]]:
    predictions: dict[str, list[list[float]]] = {}
    image_paths = sorted(path for path in images_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
    results = model.predict(source=[str(path) for path in image_paths], conf=conf, verbose=False)
    for image_path, result in zip(image_paths, results):
        boxes_xyxy: list[list[float]] = []
        if result.boxes is not None and len(result.boxes) > 0:
            xyxy = result.boxes.xyxy.detach().cpu().numpy()
            boxes_xyxy = [[float(v) for v in box] for box in xyxy]
        predictions[image_path.name] = boxes_xyxy
    return predictions


def load_bgr_image(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to read image: {image_path}")
    return image


def build_top_view(image_path: Path) -> np.ndarray:
    image = load_bgr_image(image_path)
    warped = build_gui_consistent_warp(image)
    if warped is None:
        return cv2.resize(image, (1000, 500), interpolation=cv2.INTER_AREA)
    return warped


def cache_top_views(images_dir: Path, cache_dir: Path) -> dict[str, Path]:
    ensure_dir(cache_dir)
    cached: dict[str, Path] = {}
    for image_path in sorted(path for path in images_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS):
        target_path = cache_dir / f"{image_path.stem}.jpg"
        if not target_path.exists():
            warped = build_top_view(image_path)
            cv2.imwrite(str(target_path), warped)
        cached[image_path.name] = target_path
    return cached


def top_view_descriptor(top_view_bgr: np.ndarray) -> np.ndarray:
    resized = cv2.resize(top_view_bgr, (320, 160), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

    hist_h = cv2.calcHist([hsv], [0], None, [24], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [16], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten()

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    patch = cv2.resize(gray, (32, 16), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()

    descriptor = np.concatenate([hist_h, hist_s, hist_v, patch], axis=0).astype(np.float32)
    norm = float(np.linalg.norm(descriptor))
    return descriptor / norm if norm > 0 else descriptor


def cosine_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    return 1.0 - float(np.dot(vec_a, vec_b))


def build_retrieval_index(cache_map: dict[str, Path]) -> dict[str, np.ndarray]:
    return {name: top_view_descriptor(load_bgr_image(path)) for name, path in cache_map.items()}


def canonical_table_id(image_name: str) -> str:
    """Collapse view/hash variants into a stable table identifier.

    Examples:
    - 10a_png.rf.xxx.jpg -> 10
    - 21t_png.rf.xxx.jpg -> 21
    - 42_png.rf.xxx.jpg  -> 42
    """
    stem = Path(image_name).stem
    stem = stem.split(".rf")[0]
    prefix = stem.split("_")[0]
    if prefix and prefix[-1] in {"a", "t", "f"} and prefix[:-1].isdigit():
        return prefix[:-1]
    return prefix


def filter_gallery_excluding_queries(
    gallery_cache_map: dict[str, Path],
    query_cache_map: dict[str, Path],
) -> dict[str, Path]:
    """Remove exact query-image name overlaps from retrieval gallery."""
    query_names = set(query_cache_map)
    return {name: path for name, path in gallery_cache_map.items() if name not in query_names}


def filter_gallery_excluding_table_groups(
    gallery_cache_map: dict[str, Path],
    query_cache_map: dict[str, Path],
) -> dict[str, Path]:
    """Remove gallery images that belong to the same table-group ids as queries."""
    query_group_ids = {canonical_table_id(name) for name in query_cache_map}
    return {
        name: path
        for name, path in gallery_cache_map.items()
        if canonical_table_id(name) not in query_group_ids
    }


def retrieve_nearest_table(
    query_image_name: str,
    query_cache_map: dict[str, Path],
    train_index: dict[str, np.ndarray],
) -> tuple[str, float]:
    if not train_index:
        raise ValueError("Retrieval gallery is empty after filtering overlaps.")
    query_desc = top_view_descriptor(load_bgr_image(query_cache_map[query_image_name]))
    best_name = ""
    best_distance = math.inf
    for train_name, train_desc in train_index.items():
        distance = cosine_distance(query_desc, train_desc)
        if distance < best_distance:
            best_name = train_name
            best_distance = distance
    return best_name, best_distance


def retrieve_topk_tables(
    query_image_name: str,
    query_cache_map: dict[str, Path],
    train_index: dict[str, np.ndarray],
    k: int = 5,
) -> list[tuple[str, float]]:
    if not train_index:
        raise ValueError("Retrieval gallery is empty after filtering overlaps.")
    query_desc = top_view_descriptor(load_bgr_image(query_cache_map[query_image_name]))
    ranked: list[tuple[str, float]] = []
    for train_name, train_desc in train_index.items():
        ranked.append((train_name, cosine_distance(query_desc, train_desc)))
    ranked.sort(key=lambda item: item[1])
    return ranked[:k]


def plot_image_grid(items: list[tuple[str, Path]], cols: int = 2, figsize: tuple[int, int] = (12, 8)) -> None:
    rows = math.ceil(len(items) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes_array = np.array(axes, dtype=object).reshape(-1)
    for ax in axes_array:
        ax.axis("off")
    for ax, (title, path) in zip(axes_array, items):
        image = cv2.cvtColor(load_bgr_image(path), cv2.COLOR_BGR2RGB)
        ax.imshow(image)
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()


def draw_boxes(image_path: Path, boxes_xyxy: list[list[float]], color: tuple[int, int, int]) -> np.ndarray:
    image = load_bgr_image(image_path).copy()
    for x1, y1, x2, y2 in boxes_xyxy:
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
    return image


def save_detection_overlay(
    image_path: Path,
    pred_boxes: list[list[float]],
    gt_boxes_xywh: list[list[float]],
    output_path: Path,
) -> Path:
    overlay = draw_boxes(image_path, [coco_xywh_to_xyxy(box) for box in gt_boxes_xywh], (0, 255, 0))
    for x1, y1, x2, y2 in pred_boxes:
        cv2.rectangle(overlay, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
    cv2.imwrite(str(output_path), overlay)
    return output_path
