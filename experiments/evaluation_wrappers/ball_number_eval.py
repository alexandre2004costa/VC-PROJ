"""Detailed evaluation for numbered ball predictions.

The ground truth contains families instead of exact numbers, so this evaluator
converts predicted numbers back to families and reports localization, family
classification, number validity, and per-family recall.
"""

import argparse
import os

import cv2

from task1 import collect_images, detect_ball_numbers
from experiments.evaluation_wrappers.evaluation import (
    BALL_CATEGORIES,
    compute_iou,
    get_gt_boxes_for_image,
    load_coco_annotations,
)


DEFAULT_IMAGES_DIR = "new"
DEFAULT_COCO_PATH = "new/_annotations.coco.json"
DEFAULT_DEBUG_DIR = "eval_output/ball_number_eval"


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def match_predictions(predictions, gt_boxes_info, iou_threshold=0.3, require_family=False):
    matched_gt = set()
    matched_pred = set()
    pairings = []

    pred_boxes = [[b["x"], b["y"], b["w"], b["h"]] for b in predictions]
    gt_boxes = [ann["bbox"] for ann in gt_boxes_info]

    for pi, pred in enumerate(pred_boxes):
        best_iou = 0.0
        best_gi = -1
        for gi, gt in enumerate(gt_boxes):
            if gi in matched_gt:
                continue
            if require_family and predictions[pi]["family"] != gt_boxes_info[gi]["category_name"]:
                continue
            iou = compute_iou(pred, gt)
            if iou > best_iou:
                best_iou = iou
                best_gi = gi
        if best_iou >= iou_threshold and best_gi != -1:
            matched_gt.add(best_gi)
            matched_pred.add(pi)
            pairings.append((pi, best_gi))

    return matched_pred, matched_gt, pairings


def save_debug_image(image_path, predictions, gt_boxes_info, loc_matched_pred, fam_matched_pred, fam_matched_gt, out_path):
    image = cv2.imread(image_path)
    if image is None:
        return

    debug = image.copy()

    for gi, ann in enumerate(gt_boxes_info):
        x, y, w, h = [int(float(v)) for v in ann["bbox"]]
        if gi in fam_matched_gt:
            color = (0, 200, 0)
        else:
            color = (0, 0, 255)
        cv2.rectangle(debug, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            debug,
            f"GT:{ann['category_name']}",
            (x, max(14, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
        )

    for pi, pred in enumerate(predictions):
        x = int(pred["x"])
        y = int(pred["y"])
        w = int(pred["w"])
        h = int(pred["h"])

        if pi in fam_matched_pred:
            color = (255, 128, 0)
            prefix = "TP"
        elif pi in loc_matched_pred:
            color = (255, 0, 255)
            prefix = "TYPE"
        else:
            color = (0, 255, 255)
            prefix = "FP"

        label = pred["number"] if pred["number"] is not None else "?"
        cv2.rectangle(debug, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            debug,
            f"{prefix}:{label}/{pred['family']}",
            (x, y + h + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
        )

    cv2.imwrite(out_path, debug)


def evaluate_image(image_path, gt_boxes_info, debug_dir, iou_threshold=0.3):
    result = detect_ball_numbers(image_path, debug_dir)
    predictions = result["balls"]

    gt_boxes_info = [ann for ann in gt_boxes_info if ann["category_name"] in BALL_CATEGORIES]

    loc_matched_pred, loc_matched_gt, _ = match_predictions(
        predictions, gt_boxes_info, iou_threshold=iou_threshold, require_family=False
    )
    fam_matched_pred, fam_matched_gt, _ = match_predictions(
        predictions, gt_boxes_info, iou_threshold=iou_threshold, require_family=True
    )

    localization_tp = len(loc_matched_pred)
    family_tp = len(fam_matched_pred)
    type_mismatch = localization_tp - family_tp
    fp = len(predictions) - family_tp
    fn = len(gt_boxes_info) - family_tp

    numbers = [p["number"] for p in predictions if p["number"] is not None]
    duplicate_numbers = len(numbers) - len(set(numbers))
    invalid_numbers = sum(
        1 for p in predictions if p["number"] is None or p["number"] < 0 or p["number"] > 15
    )

    out_name = os.path.splitext(os.path.basename(image_path))[0] + "_number_eval.png"
    save_debug_image(
        image_path,
        predictions,
        gt_boxes_info,
        loc_matched_pred,
        fam_matched_pred,
        fam_matched_gt,
        os.path.join(debug_dir, out_name),
    )

    per_family_gt = {}
    per_family_matched = {}
    for gi, ann in enumerate(gt_boxes_info):
        family = ann["category_name"]
        per_family_gt[family] = per_family_gt.get(family, 0) + 1
        per_family_matched[family] = per_family_matched.get(family, 0) + (1 if gi in fam_matched_gt else 0)

    return {
        "gt_total": len(gt_boxes_info),
        "pred_total": len(predictions),
        "localization_tp": localization_tp,
        "family_tp": family_tp,
        "type_mismatch": type_mismatch,
        "fp": fp,
        "fn": fn,
        "duplicate_numbers": duplicate_numbers,
        "invalid_numbers": invalid_numbers,
        "per_family_gt": per_family_gt,
        "per_family_matched": per_family_matched,
    }


def evaluate_dataset(images_dir, coco_json_path, debug_dir, iou_threshold=0.3):
    ensure_dir(debug_dir)
    coco_images, coco_annotations, _ = load_coco_annotations(coco_json_path)
    image_files = collect_images([images_dir])

    total_gt = 0
    total_pred = 0
    total_loc_tp = 0
    total_family_tp = 0
    total_fp = 0
    total_fn = 0
    total_type_mismatch = 0
    total_duplicate_numbers = 0
    total_invalid_numbers = 0
    all_family_gt = {}
    all_family_matched = {}

    '''print("\nImage                                                GT  Det  Family%  WrongTy  Extra  Miss")
    print("──────────────────────────────────────────────────────────────────────────────────────")
    print("Note: exact 1..15 accuracy cannot be measured from this COCO file because it only")
    print("stores Cue / Black / Solid / Striped labels. This evaluator measures box+family")
    print("correctness derived from the predicted number and also reports number validity stats.")
    print("──────────────────────────────────────────────────────────────────────────────────────")'''

    for image_path in image_files:
        fname = os.path.basename(image_path)
        gt_boxes_info = get_gt_boxes_for_image(fname, coco_images, coco_annotations)
        if not gt_boxes_info:
            continue

        stats = evaluate_image(image_path, gt_boxes_info, debug_dir, iou_threshold)
        total_gt += stats["gt_total"]
        total_pred += stats["pred_total"]
        total_loc_tp += stats["localization_tp"]
        total_family_tp += stats["family_tp"]
        total_fp += stats["fp"]
        total_fn += stats["fn"]
        total_type_mismatch += stats["type_mismatch"]
        total_duplicate_numbers += stats["duplicate_numbers"]
        total_invalid_numbers += stats["invalid_numbers"]

        for family, count in stats["per_family_gt"].items():
            all_family_gt[family] = all_family_gt.get(family, 0) + count
            all_family_matched[family] = all_family_matched.get(family, 0) + stats["per_family_matched"].get(family, 0)

        family_pct = 100.0 * stats["family_tp"] / stats["gt_total"] if stats["gt_total"] else 0.0
        '''print(
            f"  {fname:<48} {stats['gt_total']:>4} {stats['pred_total']:>4}"
            f" {family_pct:>7.0f}% {stats['type_mismatch']:>8} {stats['fp']:>6} {stats['fn']:>5}"
        )'''

    localization_precision = total_loc_tp / total_pred if total_pred else 0.0
    localization_recall = total_loc_tp / total_gt if total_gt else 0.0
    localization_f1 = (
        2.0 * localization_precision * localization_recall / (localization_precision + localization_recall)
        if (localization_precision + localization_recall)
        else 0.0
    )

    family_precision = total_family_tp / total_pred if total_pred else 0.0
    family_recall = total_family_tp / total_gt if total_gt else 0.0
    family_f1 = (
        2.0 * family_precision * family_recall / (family_precision + family_recall)
        if (family_precision + family_recall)
        else 0.0
    )

    print("\n──────────────────────────────────────────────────────────────────────────────────────")
    print("Localization Only")
    print(f"  Precision          : {localization_precision:.3f}")
    print(f"  Recall             : {localization_recall:.3f}")
    print(f"  F1 Score           : {localization_f1:.3f}")
    print("\nNumber-Derived Family")
    print(f"  Total GT balls     : {total_gt}")
    print(f"  Total predicted    : {total_pred}")
    print(f"  Correct family TP  : {total_family_tp}")
    print(f"  Type mismatches    : {total_type_mismatch}")
    print(f"  Extra (FP)         : {total_fp}")
    print(f"  Missed (FN)        : {total_fn}")
    print(f"  Precision          : {family_precision:.3f}")
    print(f"  Recall             : {family_recall:.3f}")
    print(f"  F1 Score           : {family_f1:.3f}")
    print("\nNumber Validity")
    print(f"  Invalid numbers    : {total_invalid_numbers}")
    print(f"  Duplicate numbers  : {total_duplicate_numbers}")

    print("\nPer Family")
    print("  Family         GT  Matched   Recall%   Missed")
    print("  ─────────────────────────────────────────────")
    for family in sorted(all_family_gt):
        gt_count = all_family_gt[family]
        matched = all_family_matched.get(family, 0)
        missed = gt_count - matched
        recall_pct = 100.0 * matched / gt_count if gt_count else 0.0
        print(f"  {family:<12} {gt_count:>3} {matched:>8} {recall_pct:>8.1f}% {missed:>8}")
    print("──────────────────────────────────────────────────────────────────────────────────────")

    return {
        "localization_precision": localization_precision,
        "localization_recall": localization_recall,
        "localization_f1": localization_f1,
        "family_precision": family_precision,
        "family_recall": family_recall,
        "family_f1": family_f1,
        "type_mismatch": total_type_mismatch,
        "invalid_numbers": total_invalid_numbers,
        "duplicate_numbers": total_duplicate_numbers,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate ball-number predictions against the available COCO family labels."
    )
    parser.add_argument("--images-dir", default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--coco-json", default=DEFAULT_COCO_PATH)
    parser.add_argument("--debug-dir", default=DEFAULT_DEBUG_DIR)
    parser.add_argument("--iou-threshold", type=float, default=0.3)
    args = parser.parse_args()

    evaluate_dataset(
        images_dir=args.images_dir,
        coco_json_path=args.coco_json,
        debug_dir=args.debug_dir,
        iou_threshold=args.iou_threshold,
    )


if __name__ == "__main__":
    main()
