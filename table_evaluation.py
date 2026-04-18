import argparse
import os

import cv2
import numpy as np

from table_detect import DEFAULTS, detect_table
from table_eval_core import (
    DEFAULT_COCO_PATH,
    load_coco_annotations,
    score_detected_quads,
)


DEFAULT_IMAGES_DIR = "new"
DEFAULT_DEBUG_DIR = "eval_output/table_eval"


def draw_quad(img, quad, color, thickness, label=None):
    if quad is None:
        return
    quad_int = np.array(quad, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [quad_int], True, color, thickness)
    if label is not None:
        pts = quad_int.reshape(4, 2)
        top_left = tuple(np.int32(pts[0]))
        cv2.putText(img, label, (top_left[0], top_left[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(img, label, (top_left[0], top_left[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)


def save_debug_overlay(output_path, image, score_info):
    debug = image.copy()

    side_colors = [(255, 0, 255), (255, 120, 0), (0, 255, 120), (255, 0, 120)]
    dot_groups = score_info["dot_groups"]
    dot_centers = score_info["dot_centers"]

    if dot_groups is not None:
        for side_idx, points in enumerate(dot_groups):
            color = side_colors[side_idx % len(side_colors)]
            for point in points:
                px, py = int(round(point[0])), int(round(point[1]))
                cv2.rectangle(debug, (px - 4, py - 4), (px + 4, py + 4), color, 1)
    else:
        for point in dot_centers:
            px, py = int(round(point[0])), int(round(point[1]))
            cv2.rectangle(debug, (px - 4, py - 4), (px + 4, py + 4), (255, 0, 255), 1)

    draw_quad(debug, score_info["dot_quad"], (255, 255, 255), 2, "dot fit")
    draw_quad(debug, score_info["ref_table_quad"], (0, 255, 255), 2, "gt table")
    draw_quad(debug, score_info["pred_carpet"], (0, 255, 0), 2, "pred carpet")
    draw_quad(debug, score_info["pred_table"], (255, 0, 0), 2, "pred table")

    lines = [
        f"Dots: {score_info['dot_count']}",
        f"Carpet sim: {score_info['carpet_score']:.3f}  ang: {score_info['carpet_mean_angle_deg']:.2f}  viol: {score_info['carpet_mean_violation_px']:.1f}",
        f"Table sim:  {score_info['table_score']:.3f}  ang: {score_info['table_mean_angle_deg']:.2f}  abs: {score_info['table_mean_distance_px']:.1f}  asym: {score_info['table_mean_weighted_distance_px']:.1f}",
        f"Table ref: {score_info['table_reference_source']}  outside: {score_info['table_mean_outside_error_px']:.1f}  inside: {score_info['table_mean_inside_error_px']:.1f}",
        f"Overall: {score_info['overall_score']:.3f}",
    ]
    for i, text in enumerate(lines):
        y = 28 + i * 24
        cv2.putText(debug, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3)
        cv2.putText(debug, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)

    cv2.imwrite(output_path, debug)


def evaluate_image(image_path, images_by_key, annotations_by_image, debug_dir, params, dot_position_ratio):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")

    pred_table, pred_carpet, _, _, _ = detect_table(image.copy(), params)
    score_info = score_detected_quads(
        image_path=image_path,
        pred_carpet=pred_carpet,
        pred_table=pred_table,
        images_by_key=images_by_key,
        annotations_by_image=annotations_by_image,
    )

    out_name = os.path.splitext(os.path.basename(image_path))[0] + "_table_eval.png"
    save_debug_overlay(os.path.join(debug_dir, out_name), image, score_info)
    return score_info


def evaluate_dataset(images_dir, coco_json_path, debug_dir, dot_position_ratio):
    os.makedirs(debug_dir, exist_ok=True)

    images_by_key, annotations_by_image, _ = load_coco_annotations(coco_json_path)
    params = DEFAULTS.copy()

    image_files = sorted(
        os.path.join(images_dir, name)
        for name in os.listdir(images_dir)
        if name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
    )

    stats = []
    print(f"\n{'Image':<42} {'Dots':>4} {'Carpet':>8} {'Table':>8} {'Overall':>8}")
    print("─" * 80)

    for image_path in image_files:
        try:
            result = evaluate_image(
                image_path=image_path,
                images_by_key=images_by_key,
                annotations_by_image=annotations_by_image,
                debug_dir=debug_dir,
                params=params,
                dot_position_ratio=dot_position_ratio,
            )
        except Exception as exc:
            print(f"{os.path.basename(image_path):<42} ERROR   {exc}")
            continue

        stats.append(result)
        print(
            f"{result['image']:<42} "
            f"{result['dot_count']:>4} "
            f"{result['carpet_score']:>8.3f} "
            f"{result['table_score']:>8.3f} "
            f"{result['overall_score']:>8.3f}"
        )

    if not stats:
        raise SystemExit("No images were evaluated successfully.")

    n = len(stats)
    mean_carpet = sum(item["carpet_score"] for item in stats) / n
    mean_table = sum(item["table_score"] for item in stats) / n
    mean_overall = sum(item["overall_score"] for item in stats) / n
    mean_carpet_angle = sum(item["carpet_mean_angle_deg"] for item in stats) / n
    mean_table_angle = sum(item["table_mean_angle_deg"] for item in stats) / n
    mean_carpet_viol = sum(item["carpet_mean_violation_px"] for item in stats) / n
    mean_table_viol = sum(item["table_mean_violation_px"] for item in stats) / n

    print("\nSummary")
    print(f"Images evaluated: {n}")
    print(f"Mean carpet similarity: {mean_carpet:.4f}")
    print(f"Mean table similarity:  {mean_table:.4f}")
    print(f"Mean overall:           {mean_overall:.4f}")
    print(f"Mean carpet angle:      {mean_carpet_angle:.4f} deg")
    print(f"Mean table angle:       {mean_table_angle:.4f} deg")
    print(f"Mean carpet violation:  {mean_carpet_viol:.4f} px")
    print(f"Mean table violation:   {mean_table_viol:.4f} px")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate carpet/table detection using rail-dot annotations from COCO."
    )
    parser.add_argument("--images-dir", default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--coco-json", default=DEFAULT_COCO_PATH)
    parser.add_argument("--debug-dir", default=DEFAULT_DEBUG_DIR)
    parser.add_argument(
        "--dot-position-ratio",
        type=float,
        default=0.50,
        help="Unused in the current dot-geometry-only score; kept for CLI compatibility",
    )
    args = parser.parse_args()

    evaluate_dataset(
        images_dir=args.images_dir,
        coco_json_path=args.coco_json,
        debug_dir=args.debug_dir,
        dot_position_ratio=args.dot_position_ratio,
    )


if __name__ == "__main__":
    main()
