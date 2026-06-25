import cv2
import os

from ultralytics import YOLO

import task1


print("Loading YOLO hybrid detector.")
YOLO_MODEL = YOLO("runs/detect/output/phase1_yolo/yolov8m_1class_heavy_aug/weights/best.pt")


def hybrid_detect_ball_numbers(image_path, debug_dir=task1.DEFAULT_DEBUG_DIR, top_view_dir=None):
    """Task 1 detector using YOLO boxes and task1 classification."""
    task1.ensure_dir(debug_dir)

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")

    base = os.path.basename(image_path)
    name, ext = os.path.splitext(base)
    if ext == "":
        ext = ".png"

    results = YOLO_MODEL(image, verbose=False, conf=0.79)[0]

    predictions = []
    idx = 1
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
        w, h = x2 - x1, y2 - y1

        if w < 5 or h < 5:
            continue

        ball_crop = image[y1:y2, x1:x2]

        try:
            cls = task1.classify_ball_number(ball_crop)
            predictions.append(
                {
                    "id": idx,
                    "x": x1,
                    "y": y1,
                    "w": w,
                    "h": h,
                    "cx": x1 + w // 2,
                    "cy": y1 + h // 2,
                    "family": cls["family"],
                    "family_confidence": cls["family_confidence"],
                    "color": cls["color"],
                    "color_confidence": cls["color_confidence"],
                    "number": cls["number"],
                    "confidence": cls["confidence"],
                    "_features": cls["features"],
                }
            )
            idx += 1
        except Exception:
            continue

    task1.apply_number_consistency(predictions)

    for pred in predictions:
        pred.pop("_features", None)
        pred.pop("_geometry_score", None)

    debug_image = task1.draw_predictions(image, predictions)
    debug_path = os.path.join(debug_dir, f"{name}_hybrid_debug{ext}")
    cv2.imwrite(debug_path, debug_image)

    return {
        "image_path": str(image_path),
        "num_balls": len(predictions),
        "balls": predictions,
    }


task1.detect_ball_numbers = hybrid_detect_ball_numbers


def main():
    print("\nRunning YOLO + task1 hybrid evaluation.\n")

    class DummyArgs:
        images_dir = "development_set"
        coco_json = "new/_annotations.coco.json"
        iou_threshold = 0.3
        class_mode = "family-from-number"
        iou_average = "all-gt"
        verbose = False
        compare_baseline = True
        debug_dir = "eval_output/hybrid_professor_metrics"
        limit = None

    task1.run_professor_metrics(DummyArgs())


if __name__ == "__main__":
    main()
