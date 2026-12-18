"""Utilities for Task 3 ball detection and table retrieval notebook.

This module keeps the notebook compact by bundling:
- COCO -> YOLO dataset export for single-class ball detection
- COCO -> YOLO dataset export for multi-class ball detection (position + family)
- simple evaluation helpers for YOLO predictions
- top-view caching via the existing task1 table warp
- table-retrieval descriptors based on warped-table appearance
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np

from task1 import (
    build_gui_consistent_warp,
    detect_ball_numbers,
    detect_table,
    order_points_for_warp,
    resolve_view,
    warp_destination_for_view,
)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BALL_CATEGORY_NAMES = {"Black", "Cue", "Solid", "Striped", "balls"}
BALL_FAMILY_CLASSES = ["Black", "Cue", "Solid", "Striped"]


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


def compute_top_view_transform(
    image: np.ndarray,
    width: int = 1000,
    height: int = 500,
) -> np.ndarray | None:
    view = resolve_view(image)
    table_quad, _, _, _ = detect_table(image.copy())
    if table_quad is None or len(table_quad) != 4:
        return None

    src = order_points_for_warp(table_quad, view)
    dst = warp_destination_for_view(view, width, height)
    return cv2.getPerspectiveTransform(src, dst)


def build_top_view_with_transform(
    image_path: Path,
    width: int = 1000,
    height: int = 500,
) -> tuple[np.ndarray, np.ndarray | None]:
    image = load_bgr_image(image_path)
    transform = compute_top_view_transform(image, width=width, height=height)
    if transform is not None:
        warped = cv2.warpPerspective(image, transform, (width, height))
        return warped, transform

    warped = build_gui_consistent_warp(image)
    if warped is not None:
        return warped, None
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA), None


def build_top_view(image_path: Path) -> np.ndarray:
    warped, _ = build_top_view_with_transform(image_path)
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


def project_points_to_top_view(
    image_path: Path,
    points_xy: np.ndarray,
    width: int = 1000,
    height: int = 500,
) -> np.ndarray:
    image = load_bgr_image(image_path)
    transform = compute_top_view_transform(image, width=width, height=height)
    if transform is None:
        image_h, image_w = image.shape[:2]
        scaled = points_xy.astype(np.float32).copy()
        scaled[:, 0] = scaled[:, 0] * (width / max(1.0, float(image_w)))
        scaled[:, 1] = scaled[:, 1] * (height / max(1.0, float(image_h)))
        return scaled

    reshaped = points_xy.astype(np.float32).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(reshaped, transform).reshape(-1, 2)
    return projected


def _add_point_to_grid(grid: np.ndarray, class_idx: int, x_norm: float, y_norm: float) -> None:
    rows, cols = grid.shape[1:]
    gx = float(np.clip(x_norm, 0.0, 1.0)) * max(1, cols - 1)
    gy = float(np.clip(y_norm, 0.0, 1.0)) * max(1, rows - 1)

    x0 = int(math.floor(gx))
    y0 = int(math.floor(gy))
    x1 = min(cols - 1, x0 + 1)
    y1 = min(rows - 1, y0 + 1)
    dx = gx - x0
    dy = gy - y0

    grid[class_idx, y0, x0] += (1.0 - dx) * (1.0 - dy)
    grid[class_idx, y0, x1] += dx * (1.0 - dy)
    grid[class_idx, y1, x0] += (1.0 - dx) * dy
    grid[class_idx, y1, x1] += dx * dy


def build_layout_descriptor(
    image_path: Path,
    centers_and_classes: list[tuple[float, float, int]],
    class_count: int = len(BALL_FAMILY_CLASSES),
    grid_shape: tuple[int, int] = (10, 20),
    top_view_size: tuple[int, int] = (1000, 500),
) -> np.ndarray:
    width, height = top_view_size
    grid = np.zeros((class_count, grid_shape[0], grid_shape[1]), dtype=np.float32)
    counts = np.zeros(class_count, dtype=np.float32)

    if centers_and_classes:
        raw_points = np.array([[cx, cy] for cx, cy, _ in centers_and_classes], dtype=np.float32)
        projected = project_points_to_top_view(image_path, raw_points, width=width, height=height)
        for (px, py), (_, _, class_idx) in zip(projected, centers_and_classes):
            if not (0 <= class_idx < class_count):
                continue
            _add_point_to_grid(grid, class_idx, px / max(1.0, width - 1), py / max(1.0, height - 1))
            counts[class_idx] += 1.0

    total = float(np.sum(counts))
    if total > 0:
        counts /= total

    descriptor = np.concatenate([grid.reshape(-1), counts], axis=0).astype(np.float32)
    norm = float(np.linalg.norm(descriptor))
    return descriptor / norm if norm > 0 else descriptor


def build_layout_index_from_annotations(
    records: list[ImageRecord],
    boxes_by_image_id: dict[int, list[tuple[list[float], int]]],
    class_count: int = len(BALL_FAMILY_CLASSES),
    grid_shape: tuple[int, int] = (10, 20),
    top_view_size: tuple[int, int] = (1000, 500),
) -> dict[str, np.ndarray]:
    index: dict[str, np.ndarray] = {}
    for record in records:
        centers_and_classes = []
        for bbox, class_idx in boxes_by_image_id.get(record.image_id, []):
            x, y, w, h = bbox
            centers_and_classes.append((x + w / 2.0, y + h / 2.0, class_idx))
        index[record.image_path.name] = build_layout_descriptor(
            record.image_path,
            centers_and_classes,
            class_count=class_count,
            grid_shape=grid_shape,
            top_view_size=top_view_size,
        )
    return index


def collect_task1_layout_predictions(
    image_paths_by_name: dict[str, Path],
    cache_json: Path,
    debug_dir: Path,
) -> dict[str, dict[str, Any]]:
    ensure_dir(cache_json.parent)
    ensure_dir(debug_dir)

    cache: dict[str, dict[str, Any]] = {}
    if cache_json.exists():
        with cache_json.open("r", encoding="utf-8") as handle:
            cache = json.load(handle)

    updated = False
    for image_name, image_path in sorted(image_paths_by_name.items()):
        if image_name in cache:
            continue

        result = detect_ball_numbers(str(image_path), debug_dir=str(debug_dir))
        cache[image_name] = {
            "image_path": str(image_path),
            "balls": [
                {
                    "cx": int(ball["cx"]),
                    "cy": int(ball["cy"]),
                    "family": str(ball["family"]),
                }
                for ball in result["balls"]
                if str(ball.get("family")) in BALL_FAMILY_CLASSES
            ],
        }
        updated = True

    if updated:
        with cache_json.open("w", encoding="utf-8") as handle:
            json.dump(cache, handle, indent=2, sort_keys=True)
    return cache


def build_layout_index_from_task1_cache(
    task1_cache: dict[str, dict[str, Any]],
    class_names: list[str] = BALL_FAMILY_CLASSES,
    grid_shape: tuple[int, int] = (10, 20),
    top_view_size: tuple[int, int] = (1000, 500),
) -> dict[str, np.ndarray]:
    index: dict[str, np.ndarray] = {}
    for image_name, payload in task1_cache.items():
        image_path = Path(str(payload["image_path"]))
        centers_and_classes = []
        for ball in payload.get("balls", []):
            family = str(ball.get("family"))
            if family not in class_names:
                continue
            centers_and_classes.append((float(ball["cx"]), float(ball["cy"]), class_names.index(family)))
        index[image_name] = build_layout_descriptor(
            image_path,
            centers_and_classes,
            class_count=len(class_names),
            grid_shape=grid_shape,
            top_view_size=top_view_size,
        )
    return index


def build_layout_index_from_multiclass_predictions(
    records: list[ImageRecord],
    predictions_by_name: dict[str, list[tuple[list[float], int, float]]],
    class_names: list[str] = BALL_FAMILY_CLASSES,
    grid_shape: tuple[int, int] = (10, 20),
    top_view_size: tuple[int, int] = (1000, 500),
) -> dict[str, np.ndarray]:
    index: dict[str, np.ndarray] = {}
    for record in records:
        centers_and_classes = []
        for box, class_idx, _ in predictions_by_name.get(record.image_path.name, []):
            x1, y1, x2, y2 = box
            if not (0 <= class_idx < len(class_names)):
                continue
            centers_and_classes.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0, class_idx))
        index[record.image_path.name] = build_layout_descriptor(
            record.image_path,
            centers_and_classes,
            class_count=len(class_names),
            grid_shape=grid_shape,
            top_view_size=top_view_size,
        )
    return index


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


def retrieve_topk_from_index(
    query_name: str,
    query_index: dict[str, np.ndarray],
    gallery_index: dict[str, np.ndarray],
    k: int = 5,
) -> list[tuple[str, float]]:
    if query_name not in query_index:
        raise KeyError(f"Query descriptor missing for: {query_name}")
    if not gallery_index:
        raise ValueError("Retrieval gallery is empty.")

    query_desc = query_index[query_name]
    ranked = [(gallery_name, cosine_distance(query_desc, gallery_desc)) for gallery_name, gallery_desc in gallery_index.items()]
    ranked.sort(key=lambda item: item[1])
    return ranked[:k]


def evaluate_retrieval_against_reference(
    query_index: dict[str, np.ndarray],
    gallery_index: dict[str, np.ndarray],
    reference_query_index: dict[str, np.ndarray],
    reference_gallery_index: dict[str, np.ndarray],
    topk: int = 5,
) -> dict[str, float]:
    query_names = sorted(set(query_index) & set(reference_query_index))
    if not query_names:
        raise ValueError("No overlapping queries between candidate and reference indices.")

    best_hit_at_1 = 0.0
    best_hit_at_k = 0.0
    topk_overlap = 0.0
    ref_dist_at_1 = 0.0
    ref_dist_at_k = 0.0
    gallery_mean_ref_dist = 0.0

    for query_name in query_names:
        candidate_ranked = retrieve_topk_from_index(query_name, query_index, gallery_index, k=topk)
        reference_ranked = retrieve_topk_from_index(query_name, reference_query_index, reference_gallery_index, k=len(reference_gallery_index))
        reference_dist_by_name = {name: distance for name, distance in reference_ranked}
        reference_topk_names = [name for name, _ in reference_ranked[:topk]]
        candidate_topk_names = [name for name, _ in candidate_ranked]
        reference_best = reference_ranked[0][0]

        best_hit_at_1 += float(candidate_topk_names[0] == reference_best)
        best_hit_at_k += float(reference_best in candidate_topk_names)
        topk_overlap += len(set(candidate_topk_names) & set(reference_topk_names)) / max(1, topk)
        ref_dist_at_1 += reference_dist_by_name[candidate_topk_names[0]]
        ref_dist_at_k += float(np.mean([reference_dist_by_name[name] for name in candidate_topk_names]))
        gallery_mean_ref_dist += float(np.mean(list(reference_dist_by_name.values())))

    n_queries = float(len(query_names))
    return {
        "queries": n_queries,
        "best_ref_hit_at_1": best_hit_at_1 / n_queries,
        f"best_ref_hit_at_{topk}": best_hit_at_k / n_queries,
        f"top{topk}_reference_overlap": topk_overlap / n_queries,
        "mean_ref_distance_at_1": ref_dist_at_1 / n_queries,
        f"mean_ref_distance_at_{topk}": ref_dist_at_k / n_queries,
        "gallery_mean_ref_distance": gallery_mean_ref_dist / n_queries,
    }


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


# --- Multi-class (position + family) detection: dataset export, inference, eval ---


def load_coco_records_multiclass(
    coco_json: Path,
    images_dir: Path,
    class_names: list[str] = BALL_FAMILY_CLASSES,
) -> tuple[list[ImageRecord], dict[int, list[tuple[list[float], int]]]]:
    """Like `load_coco_records`, but keeps each box's category as a class index
    into `class_names` instead of discarding it. Categories not in `class_names`
    (e.g. "Dot") are dropped entirely, matching the professor's spec."""
    with coco_json.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    category_name_by_id = {int(cat["id"]): str(cat["name"]) for cat in payload["categories"]}
    class_index_by_category_id = {
        category_id: class_names.index(name)
        for category_id, name in category_name_by_id.items()
        if name in class_names
    }

    boxes_by_image_id: dict[int, list[tuple[list[float], int]]] = {}
    for ann in payload["annotations"]:
        category_id = int(ann["category_id"])
        if category_id not in class_index_by_category_id:
            continue
        image_id = int(ann["image_id"])
        boxes_by_image_id.setdefault(image_id, []).append(
            ([float(v) for v in ann["bbox"]], class_index_by_category_id[category_id])
        )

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


def export_multiclass_split_to_yolo(
    records: list[ImageRecord],
    boxes_by_image_id: dict[int, list[tuple[list[float], int]]],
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
        for bbox, class_idx in boxes_by_image_id.get(record.image_id, []):
            cx, cy, w, h = coco_bbox_to_yolo(bbox, record.width, record.height)
            label_lines.append(f"{class_idx} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        label_path = label_out_dir / f"{record.image_path.stem}.txt"
        label_path.write_text("\n".join(label_lines), encoding="utf-8")
        count += 1
    return count


def prepare_multiclass_yolo_dataset(
    train_images_dir: Path,
    train_coco_json: Path,
    val_images_dir: Path,
    val_coco_json: Path,
    output_dir: Path,
    class_names: list[str] = BALL_FAMILY_CLASSES,
) -> Path:
    train_records, train_boxes = load_coco_records_multiclass(train_coco_json, train_images_dir, class_names)
    val_records, val_boxes = load_coco_records_multiclass(val_coco_json, val_images_dir, class_names)

    export_multiclass_split_to_yolo(
        train_records, train_boxes, output_dir / "images" / "train", output_dir / "labels" / "train"
    )
    export_multiclass_split_to_yolo(
        val_records, val_boxes, output_dir / "images" / "val", output_dir / "labels" / "val"
    )

    dataset_yaml = output_dir / "dataset.yaml"
    names_block = "\n".join(f"  {idx}: {name}" for idx, name in enumerate(class_names))
    dataset_yaml.write_text(
        "\n".join(
            [
                f"path: {output_dir.resolve().as_posix()}",
                "train: images/train",
                "val: images/val",
                "names:",
                names_block,
                "",
            ]
        ),
        encoding="utf-8",
    )
    return dataset_yaml


def run_yolo_multiclass_predictions(
    model: Any, images_dir: Path, conf: float = 0.25
) -> dict[str, list[tuple[list[float], int, float]]]:
    """Returns, per image name, a list of (box_xyxy, class_idx, confidence)."""
    predictions: dict[str, list[tuple[list[float], int, float]]] = {}
    image_paths = sorted(path for path in images_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
    results = model.predict(source=[str(path) for path in image_paths], conf=conf, verbose=False)
    for image_path, result in zip(image_paths, results):
        entries: list[tuple[list[float], int, float]] = []
        if result.boxes is not None and len(result.boxes) > 0:
            xyxy = result.boxes.xyxy.detach().cpu().numpy()
            classes = result.boxes.cls.detach().cpu().numpy()
            confs = result.boxes.conf.detach().cpu().numpy()
            for box, cls_idx, conf_value in zip(xyxy, classes, confs):
                entries.append(([float(v) for v in box], int(cls_idx), float(conf_value)))
        predictions[image_path.name] = entries
    return predictions


def greedy_match_with_class(
    pred_boxes: list[list[float]],
    target_boxes: list[list[float]],
    iou_threshold: float = 0.5,
) -> list[tuple[int, int, float]]:
    """Class-agnostic greedy IoU matching. Returns (pred_idx, target_idx, iou) triples."""
    candidates: list[tuple[float, int, int]] = []
    for pred_idx, pred_box in enumerate(pred_boxes):
        for target_idx, target_box in enumerate(target_boxes):
            iou = compute_iou(pred_box, target_box)
            if iou >= iou_threshold:
                candidates.append((iou, pred_idx, target_idx))

    candidates.sort(reverse=True)
    used_preds: set[int] = set()
    used_targets: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for iou, pred_idx, target_idx in candidates:
        if pred_idx in used_preds or target_idx in used_targets:
            continue
        used_preds.add(pred_idx)
        used_targets.add(target_idx)
        matches.append((pred_idx, target_idx, iou))
    return matches


def evaluate_multiclass_detection_predictions(
    predictions_by_name: dict[str, list[tuple[list[float], int, float]]],
    coco_json: Path,
    images_dir: Path,
    class_names: list[str] = BALL_FAMILY_CLASSES,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluates a multi-class detector two ways:
    - localization_*: class-agnostic box metrics, comparable to the single-class detector.
    - class_*: strict metrics where a true positive requires both IoU match AND correct class,
      which is what the professor's "position + class" spec actually asks for.
    """
    records, boxes_by_image_id = load_coco_records_multiclass(coco_json, images_dir, class_names)

    matched_ious: list[float] = []
    localized_tp = localized_fp = localized_fn = 0
    class_correct_given_localized = 0
    per_class = {name: {"tp": 0, "fp": 0, "fn": 0} for name in class_names}
    confusion: Counter[tuple[str, str]] = Counter()

    for record in records:
        targets = boxes_by_image_id.get(record.image_id, [])
        target_boxes = [coco_xywh_to_xyxy(box) for box, _ in targets]
        target_classes = [class_idx for _, class_idx in targets]
        preds = predictions_by_name.get(record.image_path.name, [])
        pred_boxes = [box for box, _, _ in preds]
        pred_classes = [class_idx for _, class_idx, _ in preds]

        matches = greedy_match_with_class(pred_boxes, target_boxes, iou_threshold)
        matched_pred_idx = {pred_idx for pred_idx, _, _ in matches}
        matched_target_idx = {target_idx for _, target_idx, _ in matches}

        localized_tp += len(matches)
        localized_fp += len(pred_boxes) - len(matches)
        localized_fn += len(target_boxes) - len(matches)
        matched_ious.extend(iou for _, _, iou in matches)

        for pred_idx, target_idx, _ in matches:
            true_name = class_names[target_classes[target_idx]]
            pred_name = class_names[pred_classes[pred_idx]]
            if true_name == pred_name:
                class_correct_given_localized += 1
                per_class[true_name]["tp"] += 1
            else:
                confusion[(true_name, pred_name)] += 1
                per_class[true_name]["fn"] += 1
                per_class[pred_name]["fp"] += 1

        for target_idx in range(len(target_boxes)):
            if target_idx not in matched_target_idx:
                per_class[class_names[target_classes[target_idx]]]["fn"] += 1
        for pred_idx in range(len(pred_boxes)):
            if pred_idx not in matched_pred_idx:
                per_class[class_names[pred_classes[pred_idx]]]["fp"] += 1

    loc_precision = localized_tp / max(1, localized_tp + localized_fp)
    loc_recall = localized_tp / max(1, localized_tp + localized_fn)
    loc_f1 = 2 * loc_precision * loc_recall / max(1e-9, loc_precision + loc_recall)

    per_class_metrics = {}
    for name, counts in per_class.items():
        precision = counts["tp"] / max(1, counts["tp"] + counts["fp"])
        recall = counts["tp"] / max(1, counts["tp"] + counts["fn"])
        f1 = 2 * precision * recall / max(1e-9, precision + recall)
        per_class_metrics[name] = {"precision": precision, "recall": recall, "f1": f1, **counts}

    overall_tp = sum(c["tp"] for c in per_class.values())
    overall_fp = sum(c["fp"] for c in per_class.values())
    overall_fn = sum(c["fn"] for c in per_class.values())
    class_precision = overall_tp / max(1, overall_tp + overall_fp)
    class_recall = overall_tp / max(1, overall_tp + overall_fn)
    class_f1 = 2 * class_precision * class_recall / max(1e-9, class_precision + class_recall)

    return {
        "localization_precision": loc_precision,
        "localization_recall": loc_recall,
        "localization_f1": loc_f1,
        "mean_iou": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "localized_tp": float(localized_tp),
        "localized_fp": float(localized_fp),
        "localized_fn": float(localized_fn),
        "class_accuracy_given_localized": class_correct_given_localized / max(1, localized_tp),
        "class_precision": class_precision,
        "class_recall": class_recall,
        "class_f1": class_f1,
        "per_class": per_class_metrics,
        "confusion_matched_wrong_class": dict(confusion),
    }


def draw_multiclass_boxes(
    image_path: Path,
    boxes: list[tuple[list[float], int, float]],
    class_names: list[str] = BALL_FAMILY_CLASSES,
    color: tuple[int, int, int] = (255, 0, 0),
) -> np.ndarray:
    image = load_bgr_image(image_path).copy()
    for (x1, y1, x2, y2), class_idx, conf in boxes:
        pt1, pt2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(image, pt1, pt2, color, 2)
        label = f"{class_names[class_idx]} {conf:.2f}"
        cv2.putText(image, label, (pt1[0], max(0, pt1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return image
