"""Diagnostic script for saving crops of detection/classification errors."""

import argparse
import csv
import os

import cv2

from task1 import detect_ball_numbers, collect_images
from experiments.evaluation_wrappers.ball_number_eval import match_predictions
from experiments.evaluation_wrappers.evaluation import (
    BALL_CATEGORIES,
    compute_iou,
    get_gt_boxes_for_image,
    load_coco_annotations,
)


DEFAULT_IMAGES_DIR = "new"
DEFAULT_COCO_PATH = "new/_annotations.coco.json"
DEFAULT_OUTPUT_DIR = "error_analysis"
DEFAULT_IOU = 0.3


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def crop_box(image, box, pad=8):
    h, w = image.shape[:2]
    x, y, bw, bh = box
    x1 = max(0, int(x) - pad)
    y1 = max(0, int(y) - pad)
    x2 = min(w, int(x + bw) + pad)
    y2 = min(h, int(y + bh) + pad)
    return image[y1:y2, x1:x2]


def save_crop(path, crop):
    if crop is not None and crop.size > 0:
        cv2.imwrite(path, crop)


def find_best_gt_for_pred(pred, gt_boxes_info, used_gt=None):
    if used_gt is None:
        used_gt = set()

    best_iou = 0.0
    best_idx = -1
    pred_box = [pred["x"], pred["y"], pred["w"], pred["h"]]

    for gi, gt in enumerate(gt_boxes_info):
        if gi in used_gt:
            continue
        iou = compute_iou(pred_box, gt["bbox"])
        if iou > best_iou:
            best_iou = iou
            best_idx = gi

    return best_idx, best_iou


def analyze_dataset(images_dir, coco_json_path, output_dir, iou_threshold=0.3):
    ensure_dir(output_dir)

    fp_dir = os.path.join(output_dir, "false_positives")
    fn_dir = os.path.join(output_dir, "false_negatives")
    tm_dir = os.path.join(output_dir, "type_mismatches")
    tp_dir = os.path.join(output_dir, "true_positives")

    for d in (fp_dir, fn_dir, tm_dir, tp_dir):
        ensure_dir(d)

    coco_images, coco_annotations, _ = load_coco_annotations(coco_json_path)
    image_files = collect_images([images_dir])

    csv_path = os.path.join(output_dir, "summary.csv")
    rows = []

    total_fp = 0
    total_fn = 0
    total_tm = 0
    total_tp = 0

    for image_path in image_files:
        fname = os.path.basename(image_path)
        gt_boxes_info = get_gt_boxes_for_image(fname, coco_images, coco_annotations)
        gt_boxes_info = [ann for ann in gt_boxes_info if ann["category_name"] in BALL_CATEGORIES]
        if not gt_boxes_info:
            continue

        image = cv2.imread(image_path)
        if image is None:
            continue

        result = detect_ball_numbers(image_path, debug_dir=os.path.join(output_dir, "debug"))
        predictions = result["balls"]

        loc_matched_pred, loc_matched_gt, loc_pairs = match_predictions(
            predictions, gt_boxes_info, iou_threshold=iou_threshold, require_family=False
        )
        fam_matched_pred, fam_matched_gt, fam_pairs = match_predictions(
            predictions, gt_boxes_info, iou_threshold=iou_threshold, require_family=True
        )

        fam_pair_map = {pi: gi for pi, gi in fam_pairs}
        loc_pair_map = {pi: gi for pi, gi in loc_pairs}

        base = os.path.splitext(fname)[0]

        # True positives
        for pi, gi in fam_pairs:
            pred = predictions[pi]
            gt = gt_boxes_info[gi]

            crop = crop_box(image, [pred["x"], pred["y"], pred["w"], pred["h"]])
            out_name = (
                f"{base}__tp__predfam-{pred['family']}__gtfam-{gt['category_name']}"
                f"__num-{pred['number']}.png"
            )
            save_crop(os.path.join(tp_dir, out_name), crop)

            rows.append({
                "image": fname,
                "kind": "TP",
                "pred_family": pred["family"],
                "gt_family": gt["category_name"],
                "pred_number": pred["number"],
                "iou": round(compute_iou(
                    [pred["x"], pred["y"], pred["w"], pred["h"]],
                    gt["bbox"]
                ), 4),
            })
            total_tp += 1

        # Type mismatches = localization match but wrong family
        for pi in sorted(loc_matched_pred):
            if pi in fam_matched_pred:
                continue

            gi = loc_pair_map[pi]
            pred = predictions[pi]
            gt = gt_boxes_info[gi]

            crop = crop_box(image, [pred["x"], pred["y"], pred["w"], pred["h"]])
            out_name = (
                f"{base}__type__predfam-{pred['family']}__gtfam-{gt['category_name']}"
                f"__num-{pred['number']}.png"
            )
            save_crop(os.path.join(tm_dir, out_name), crop)

            rows.append({
                "image": fname,
                "kind": "TYPE_MISMATCH",
                "pred_family": pred["family"],
                "gt_family": gt["category_name"],
                "pred_number": pred["number"],
                "iou": round(compute_iou(
                    [pred["x"], pred["y"], pred["w"], pred["h"]],
                    gt["bbox"]
                ), 4),
            })
            total_tm += 1

        # False positives = predictions with no localization match
        for pi, pred in enumerate(predictions):
            if pi in loc_matched_pred:
                continue

            crop = crop_box(image, [pred["x"], pred["y"], pred["w"], pred["h"]])
            out_name = (
                f"{base}__fp__predfam-{pred['family']}"
                f"__num-{pred['number']}__conf-{pred.get('confidence', 0):.2f}.png"
            )
            save_crop(os.path.join(fp_dir, out_name), crop)

            rows.append({
                "image": fname,
                "kind": "FP",
                "pred_family": pred["family"],
                "gt_family": "",
                "pred_number": pred["number"],
                "iou": 0.0,
            })
            total_fp += 1

        # False negatives = GT with no localization match
        for gi, gt in enumerate(gt_boxes_info):
            if gi in loc_matched_gt:
                continue

            crop = crop_box(image, gt["bbox"])
            out_name = f"{base}__fn__gtfam-{gt['category_name']}.png"
            save_crop(os.path.join(fn_dir, out_name), crop)

            rows.append({
                "image": fname,
                "kind": "FN",
                "pred_family": "",
                "gt_family": gt["category_name"],
                "pred_number": "",
                "iou": 0.0,
            })
            total_fn += 1

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image", "kind", "pred_family", "gt_family", "pred_number", "iou"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nSaved analysis to:", output_dir)
    print(f"  TP            : {total_tp}")
    print(f"  Type mismatch : {total_tm}")
    print(f"  FP            : {total_fp}")
    print(f"  FN            : {total_fn}")
    print(f"  CSV           : {csv_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Save cropped TP / FP / FN / type mismatch examples for pool-ball analysis."
    )
    parser.add_argument("--images-dir", default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--coco-json", default=DEFAULT_COCO_PATH)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--iou-threshold", type=float, default=DEFAULT_IOU)
    args = parser.parse_args()

    analyze_dataset(
        images_dir=args.images_dir,
        coco_json_path=args.coco_json,
        output_dir=args.output_dir,
        iou_threshold=args.iou_threshold,
    )


if __name__ == "__main__":
    main()
