import os
import json
import cv2
import numpy as np
from task1 import process_image

BALL_CATEGORIES = {"Solid", "Striped", "Black", "Cue"}
FELT_H_MARGIN  = 8
FELT_S_MARGIN  = 40
FELT_V_MARGIN  = 50
DARK_S_MAX     = 60
DARK_V_MAX     = 25
ERODE_TABLE    = 15
MORPH_KERNEL   = 5
AREA_MIN       = 150
AREA_MAX       = 6000
CIRCULARITY_MIN= 40
ASPECT_MIN     = 25
ASPECT_MAX     = 400


# ── Load COCO annotations ──────────────────────────────────────────────────────
def load_coco_annotations(coco_json_path):
    """
    Loads COCO JSON and returns:
    - images: dict {original_name -> {id, width, height, roboflow_filename}}
    - annotations: dict {image_id -> [{bbox, category_id, category_name}]}
    - categories: dict {id -> name}
    """
    with open(coco_json_path, "r") as f:
        coco = json.load(f)

    categories = {cat["id"]: cat["name"] for cat in coco["categories"]}

    # Map original name (e.g. "2a.png") → image info
    images = {}
    for img in coco["images"]:
        original_name = img["extra"]["name"]          # "2a.png"
        base_name     = os.path.splitext(original_name)[0]  # "2a"
        images[base_name] = {
            "id":               img["id"],
            "width":            img["width"],
            "height":           img["height"],
            "roboflow_filename": img["file_name"]
        }

    # Map image_id → list of annotations
    annotations = {}
    for ann in coco["annotations"]:
        iid = ann["image_id"]
        if iid not in annotations:
            annotations[iid] = []
        annotations[iid].append({
            "bbox":          ann["bbox"],   # [x, y, w, h] already in pixels
            "category_id":   ann["category_id"],
            "category_name": categories[ann["category_id"]]
        })

    return images, annotations, categories


# ── Match your dev set image to its COCO annotations ──────────────────────────
def get_gt_boxes_for_image(image_filename, coco_images, coco_annotations):
    fname_no_ext = os.path.splitext(image_filename)[0]

    if ".rf." in fname_no_ext:
        before_rf = fname_no_ext.split(".rf.")[0]
        original_base = before_rf.replace("_png", "")
    else:
        original_base = fname_no_ext.split("_")[0]

    if original_base not in coco_images:
        print(f"  [WARN] No COCO match for '{image_filename}' (looked for '{original_base}')")
        return []

    img_info = coco_images[original_base]
    img_id   = img_info["id"]
    
    anns = coco_annotations.get(img_id, [])
    
    # Cast all bbox values to float here, once, for everything downstream
    return [
        {
            "bbox":          [float(v) for v in ann["bbox"]],
            "category_id":   ann["category_id"],
            "category_name": ann["category_name"]
        }
        for ann in anns
    ]

# ── IoU ────────────────────────────────────────────────────────────────────────
def compute_iou(boxA, boxB):
    boxA = [float(v) for v in boxA]
    boxB = [float(v) for v in boxB]

    ax1, ay1 = boxA[0], boxA[1]
    ax2, ay2 = boxA[0] + boxA[2], boxA[1] + boxA[3]
    bx1, by1 = boxB[0], boxB[1]
    bx2, by2 = boxB[0] + boxB[2], boxB[1] + boxB[3]

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    union_area = boxA[2]*boxA[3] + boxB[2]*boxB[3] - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def evaluate_image(image_path, gt_boxes_info, debug_dir, iou_threshold=0.3):

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")
    name  = os.path.splitext(os.path.basename(image_path))[0]

    # Filter out Dots — we don't care about them
    gt_boxes_info = [a for a in gt_boxes_info if a["category_name"] in BALL_CATEGORIES]
    
    result = process_image(image_path, debug_dir,
                        felt_h_margin  = FELT_H_MARGIN,
                           felt_s_margin  = FELT_S_MARGIN,
                           felt_v_margin  = FELT_V_MARGIN,
                           dark_s_max     = DARK_S_MAX,
                           dark_v_max     = DARK_V_MAX,
                           erode_table    = ERODE_TABLE,
                           morph_kernel   = MORPH_KERNEL,
                           area_min       = AREA_MIN,
                           area_max       = AREA_MAX,
                           circularity_min= CIRCULARITY_MIN,
                           aspect_min     = ASPECT_MIN,
                           aspect_max     = ASPECT_MAX)
    pred_boxes = [[b["x"], b["y"], b["w"], b["h"]] for b in result["balls"]]
    gt_boxes   = [ann["bbox"] for ann in gt_boxes_info]

    # Match predictions → ground truth
    matched_gt   = set()
    matched_pred = set()

    for pi, pred in enumerate(pred_boxes):
        best_iou, best_gi = 0, -1
        for gi, gt in enumerate(gt_boxes):
            if gi in matched_gt:
                continue
            iou = compute_iou(pred, gt)
            if iou > best_iou:
                best_iou, best_gi = iou, gi
        if best_iou >= iou_threshold and best_gi != -1:
            matched_gt.add(best_gi)
            matched_pred.add(pi)

    tp = len(matched_pred)
    fp = len(pred_boxes) - tp   # detected but no GT match = extra/false balls
    fn = len(gt_boxes)   - tp   # GT balls we missed completely

    recall    = tp / len(gt_boxes)   if len(gt_boxes)   > 0 else 0  # % of real balls found
    precision = tp / len(pred_boxes) if len(pred_boxes) > 0 else 0  # % of detections that are real
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0)

    # ── Per category breakdown (which ball TYPES are being missed) ─────────────
    per_cat_gt      = {}
    per_cat_matched = {}
    for gi, ann in enumerate(gt_boxes_info):
        cat = ann["category_name"]
        per_cat_gt[cat]      = per_cat_gt.get(cat, 0) + 1
        per_cat_matched[cat] = per_cat_matched.get(cat, 0) + (1 if gi in matched_gt else 0)

    # ── Debug image ────────────────────────────────────────────────────────────
    debug_img = image.copy()

    for gi, ann in enumerate(gt_boxes_info):
        gt    = ann["bbox"]
        cat   = ann["category_name"]
        color = (0, 255, 0) if gi in matched_gt else (0, 0, 255)  # green=found, red=missed
        x, y, w, h = int(gt[0]), int(gt[1]), int(gt[2]), int(gt[3])
        cv2.rectangle(debug_img, (x, y), (x+w, y+h), color, 2)
        label = f"{cat} ✓" if gi in matched_gt else f"{cat} MISS"
        cv2.putText(debug_img, label, (x, y-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    for pi, pred in enumerate(pred_boxes):
        color = (255, 150, 0) if pi in matched_pred else (0, 255, 255)  # orange=TP, yellow=FP
        label = "TP" if pi in matched_pred else "FP(extra)"
        cv2.rectangle(debug_img, (pred[0], pred[1]),
                      (pred[0]+pred[2], pred[1]+pred[3]), color, 2)
        cv2.putText(debug_img, label, (pred[0], pred[1]-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    # Overlay summary stats on image
    summary_lines = [
        f"GT balls: {len(gt_boxes)}",
        f"Detected: {len(pred_boxes)}",
        f"Found: {tp} ({recall*100:.0f}%)",
        f"Missed: {fn}",
        f"Extra (FP): {fp}",
    ]
    for i, line in enumerate(summary_lines):
        cv2.putText(debug_img, line, (10, 25 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(debug_img, line, (10, 25 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1)

    cv2.imwrite(os.path.join(debug_dir, f"{name[:name.rfind('.')]}_eval.jpg"), debug_img)

    return {
        "tp": tp, "fp": fp, "fn": fn,
        "gt_total":  len(gt_boxes),
        "predicted": len(pred_boxes),
        "per_cat_gt":      per_cat_gt,
        "per_cat_matched": per_cat_matched,
    }


def evaluate_dataset(images_dir, coco_json_path, debug_dir, iou_threshold=0.3):

    os.makedirs(debug_dir, exist_ok=True)
    coco_images, coco_annotations, categories = load_coco_annotations(coco_json_path)

    image_files = sorted([f for f in os.listdir(images_dir)
                          if f.lower().endswith((".jpg", ".jpeg", ".png"))])

    total_tp = total_fp = total_fn = 0
    total_gt = 0

    # Aggregate per category across all images
    all_cat_gt      = {}
    all_cat_matched = {}

    print(f"\n{'Image':<50} {'GT':>4} {'Det':>4} {'Found%':>7} {'Missed':>7} {'Extra':>6}")
    print("─" * 80)

    for fname in image_files:
        image_path = os.path.join(images_dir, fname)
        gt_boxes   = get_gt_boxes_for_image(fname, coco_images, coco_annotations)
        if not gt_boxes:
            continue

        try:
            r = evaluate_image(image_path, gt_boxes, debug_dir, iou_threshold)
        except Exception as e:
            print(f"  [ERROR] {fname}: {e}")
            continue

        total_tp += r["tp"]
        total_fp += r["fp"]
        total_fn += r["fn"]
        total_gt += r["gt_total"]

        for cat, count in r["per_cat_gt"].items():
            all_cat_gt[cat]      = all_cat_gt.get(cat, 0) + count
            all_cat_matched[cat] = all_cat_matched.get(cat, 0) + r["per_cat_matched"].get(cat, 0)

        found_pct = r["tp"] / r["gt_total"] * 100 if r["gt_total"] > 0 else 0
        print(f"  {fname:<48} {r['gt_total']:>4} {r['predicted']:>4} "
              f"{found_pct:>6.0f}% {r['fn']:>7} {r['fp']:>6}")
        print("─" * 80)

    # ── Overall summary ────────────────────────────────────────────────────────
    precision   = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall      = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1          = (2 * precision * recall / (precision + recall)
                   if (precision + recall) > 0 else 0)
    found_pct   = total_tp / total_gt * 100 if total_gt > 0 else 0
    missed_pct  = total_fn / total_gt * 100 if total_gt > 0 else 0

    print(f"\n{'─'*80}")
    print(f"  Total GT balls     : {total_gt}")
    print(f"  Total detected     : {total_tp + total_fp}")
    print(f"  Correctly found    : {total_tp} ({found_pct:.1f}%)")
    print(f"  Missed             : {total_fn} ({missed_pct:.1f}%)")
    print(f"  Extra (false det.) : {total_fp}")
    print(f"  Precision          : {precision:.3f}")
    print(f"  Recall             : {recall:.3f}")
    print(f"  F1 Score           : {f1:.3f}")

    # ── Per ball type breakdown ────────────────────────────────────────────────
    print(f"\n  {'Ball Type':<12} {'GT':>6} {'Found':>6} {'Found%':>8} {'Missed':>8}")
    print(f"  {'─'*44}")
    for cat in sorted(all_cat_gt.keys()):
        gt_c      = all_cat_gt[cat]
        matched_c = all_cat_matched.get(cat, 0)
        missed_c  = gt_c - matched_c
        pct       = matched_c / gt_c * 100 if gt_c > 0 else 0
        print(f"  {cat:<12} {gt_c:>6} {matched_c:>6} {pct:>7.1f}% {missed_c:>8}")
    print(f"{'─'*80}\n")

    return {"precision": precision, "recall": recall, "f1": f1}


# ── Run ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    evaluate_dataset(
        images_dir    = "new",
        coco_json_path = "new/_annotations.coco.json",
        debug_dir     = "eval_output",
        iou_threshold = 0.3
    )