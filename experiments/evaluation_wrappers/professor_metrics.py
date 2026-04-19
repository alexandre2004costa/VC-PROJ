"""Professor-style metric computation.

Evaluates ball count, bounding-box IoU, missed detections, and classification
percentages in the format used for the project baseline comparison.
"""

import argparse
import contextlib
import io
import os

from task1 import collect_images, detect_ball_numbers
from experiments.evaluation_wrappers.evaluation import (
    BALL_CATEGORIES,
    compute_iou,
    get_gt_boxes_for_image,
    load_coco_annotations,
)


DEFAULT_IMAGES_DIR = "development_set"
DEFAULT_COCO_PATH = "new/_annotations.coco.json"
DEFAULT_DEBUG_DIR = "eval_output/professor_metrics"
BASELINE_METRICS = {
    "ball_count_mae": 8.9400,
    "ball_count_accuracy": 0.1000,
    "bbox_detection_iou": 0.3566,
    "avg_undetected": 0.4761835742604974,
    "avg_correct": 0.0671,
    "avg_incorrect": 0.4567,
}
METRIC_LABELS = {
    "ball_count_mae": "Ball Count MAE",
    "ball_count_accuracy": "Ball Count Accuracy",
    "bbox_detection_iou": "BBox Detection IOU",
    "avg_undetected": "Average % of undetected balls",
    "avg_correct": "Average % of correctly classified balls",
    "avg_incorrect": "Average % of incorrectly classified balls",
}
LOWER_IS_BETTER = {"ball_count_mae", "avg_undetected", "avg_incorrect"}


def family_from_number(number):
    if number == 0:
        return "Cue"
    if number == 8:
        return "Black"
    if number is None:
        return None
    if 1 <= number <= 7:
        return "Solid"
    if 9 <= number <= 15:
        return "Striped"
    return None


def predicted_label(prediction, class_mode):
    if class_mode == "number":
        return prediction.get("number")
    if class_mode == "family-from-number":
        return family_from_number(prediction.get("number"))
    return prediction.get("family")


def ground_truth_label(annotation, class_mode):
    if class_mode == "number":
        return annotation.get("number")
    return annotation["category_name"]


def match_by_iou(predictions, gt_boxes_info, iou_threshold):
    pairs = []
    for pred_index, pred in enumerate(predictions):
        pred_box = [pred["x"], pred["y"], pred["w"], pred["h"]]
        for gt_index, gt in enumerate(gt_boxes_info):
            iou = compute_iou(pred_box, gt["bbox"])
            if iou >= iou_threshold:
                pairs.append((iou, pred_index, gt_index))

    pairs.sort(reverse=True, key=lambda item: item[0])

    matched_predictions = set()
    matched_gt = set()
    matches = []
    for iou, pred_index, gt_index in pairs:
        if pred_index in matched_predictions or gt_index in matched_gt:
            continue
        matched_predictions.add(pred_index)
        matched_gt.add(gt_index)
        matches.append((pred_index, gt_index, iou))

    return matches


def evaluate_image(
    image_path,
    gt_boxes_info,
    debug_dir,
    iou_threshold,
    class_mode,
    iou_average,
    verbose,
):
    gt_boxes_info = [
        annotation
        for annotation in gt_boxes_info
        if annotation["category_name"] in BALL_CATEGORIES
    ]
    if verbose:
        result = detect_ball_numbers(image_path, debug_dir)
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            result = detect_ball_numbers(image_path, debug_dir)
    predictions = result["balls"]

    matches = match_by_iou(predictions, gt_boxes_info, iou_threshold)
    matched_gt = {gt_index for _, gt_index, _ in matches}

    correct = 0
    incorrect = 0
    matched_ious = []
    iou_by_gt = {gt_index: 0.0 for gt_index in range(len(gt_boxes_info))}

    for pred_index, gt_index, iou in matches:
        pred_label = predicted_label(predictions[pred_index], class_mode)
        gt_label = ground_truth_label(gt_boxes_info[gt_index], class_mode)
        if pred_label == gt_label and pred_label is not None:
            correct += 1
        else:
            incorrect += 1
        matched_ious.append(iou)
        iou_by_gt[gt_index] = iou

    gt_count = len(gt_boxes_info)
    pred_count = len(predictions)
    undetected = gt_count - len(matched_gt)

    if iou_average == "matched":
        bbox_iou = sum(matched_ious) / len(matched_ious) if matched_ious else 0.0
    else:
        bbox_iou = sum(iou_by_gt.values()) / gt_count if gt_count else 0.0

    return {
        "gt_count": gt_count,
        "pred_count": pred_count,
        "count_abs_error": abs(pred_count - gt_count),
        "count_correct": int(pred_count == gt_count),
        "bbox_iou": bbox_iou,
        "undetected_pct": undetected / gt_count if gt_count else 0.0,
        "correct_pct": correct / gt_count if gt_count else 0.0,
        "incorrect_pct": incorrect / gt_count if gt_count else 0.0,
    }


def evaluate_dataset(
    images_dir,
    coco_json_path,
    debug_dir,
    iou_threshold,
    class_mode,
    iou_average,
    limit,
    verbose,
    details,
    compare_baseline,
):
    os.makedirs(debug_dir, exist_ok=True)
    coco_images, coco_annotations, _ = load_coco_annotations(coco_json_path)
    image_paths = collect_images([images_dir])
    if limit is not None:
        image_paths = image_paths[:limit]

    stats = []
    detail_rows = []
    for image_path in image_paths:
        fname = os.path.basename(image_path)
        gt_boxes_info = get_gt_boxes_for_image(fname, coco_images, coco_annotations)
        if not gt_boxes_info:
            continue
        try:
            image_stats = evaluate_image(
                image_path=image_path,
                gt_boxes_info=gt_boxes_info,
                debug_dir=debug_dir,
                iou_threshold=iou_threshold,
                class_mode=class_mode,
                iou_average=iou_average,
                verbose=verbose,
            )
            stats.append(image_stats)
            detail_rows.append((os.path.basename(image_path), image_stats))
        except Exception as exc:
            print(f"[WARN] Skipping {fname}: {exc}")

    if not stats:
        raise SystemExit("No images were evaluated.")

    n_images = len(stats)
    ball_count_mae = sum(item["count_abs_error"] for item in stats) / n_images
    ball_count_accuracy = sum(item["count_correct"] for item in stats) / n_images
    bbox_detection_iou = sum(item["bbox_iou"] for item in stats) / n_images
    avg_undetected = sum(item["undetected_pct"] for item in stats) / n_images
    avg_correct = sum(item["correct_pct"] for item in stats) / n_images
    avg_incorrect = sum(item["incorrect_pct"] for item in stats) / n_images

    metrics = {
        "ball_count_mae": ball_count_mae,
        "ball_count_accuracy": ball_count_accuracy,
        "bbox_detection_iou": bbox_detection_iou,
        "avg_undetected": avg_undetected,
        "avg_correct": avg_correct,
        "avg_incorrect": avg_incorrect,
    }

    print_metrics(metrics)

    if compare_baseline:
        print_baseline_comparison(metrics)

    if details:
        print()
        print("Image                                                GT  Pred  Err  CountOK")
        print("-" * 76)
        for fname, item in detail_rows:
            err = item["pred_count"] - item["gt_count"]
            count_ok = "yes" if item["count_correct"] else "no"
            print(
                f"{fname:<50} {item['gt_count']:>3} {item['pred_count']:>5}"
                f" {err:>4}  {count_ok}"
            )

    return metrics


def print_metrics(metrics):
    print(f"{METRIC_LABELS['ball_count_mae']}:  {metrics['ball_count_mae']:.4f}")
    print(f"{METRIC_LABELS['ball_count_accuracy']}:  {metrics['ball_count_accuracy']:.4f}")
    print(f"{METRIC_LABELS['bbox_detection_iou']}:  {metrics['bbox_detection_iou']:.4f}")
    print(f"{METRIC_LABELS['avg_undetected']}: {metrics['avg_undetected']}")
    print(f"{METRIC_LABELS['avg_correct']}:  {metrics['avg_correct']:.4f}")
    print(f"{METRIC_LABELS['avg_incorrect']}:  {metrics['avg_incorrect']:.4f}")


def print_baseline_comparison(metrics):
    print()
    print("Comparison with professor baseline")
    print("-" * 90)
    print(f"{'Metric':<45} {'Baseline':>12} {'Current':>12} {'Delta':>12} {'Status':>8}")
    print("-" * 90)

    for key in (
        "ball_count_mae",
        "ball_count_accuracy",
        "bbox_detection_iou",
        "avg_undetected",
        "avg_correct",
        "avg_incorrect",
    ):
        baseline = BASELINE_METRICS[key]
        current = metrics[key]
        delta = current - baseline
        if key in LOWER_IS_BETTER:
            improved = current < baseline
        else:
            improved = current > baseline
        status = "better" if improved else "worse"
        print(
            f"{METRIC_LABELS[key]:<45} {baseline:>12.4f}"
            f" {current:>12.4f} {delta:>+12.4f} {status:>8}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Print the professor-style metrics for ball counting, boxes, and classes."
    )
    parser.add_argument("--images-dir", default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--coco-json", default=DEFAULT_COCO_PATH)
    parser.add_argument("--debug-dir", default=DEFAULT_DEBUG_DIR)
    parser.add_argument("--iou-threshold", type=float, default=0.3)
    parser.add_argument(
        "--class-mode",
        choices=("family", "family-from-number", "number"),
        default="family-from-number",
        help=(
            "Use family-from-number for this COCO dataset. Use family to judge the "
            "direct family classifier. Use number only when the GT contains numbers."
        ),
    )
    parser.add_argument(
        "--iou-average",
        choices=("all-gt", "matched"),
        default="all-gt",
        help="Average IoU over every GT ball, or only over matched detections.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--details", action="store_true")
    parser.add_argument(
        "--compare-baseline",
        action="store_true",
        help="Print a comparison against the professor baseline values.",
    )
    args = parser.parse_args()

    evaluate_dataset(
        images_dir=args.images_dir,
        coco_json_path=args.coco_json,
        debug_dir=args.debug_dir,
        iou_threshold=args.iou_threshold,
        class_mode=args.class_mode,
        iou_average=args.iou_average,
        limit=args.limit,
        verbose=args.verbose,
        details=args.details,
        compare_baseline=args.compare_baseline,
    )


if __name__ == "__main__":
    main()
