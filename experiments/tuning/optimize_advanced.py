"""Legacy Optuna search for advanced ball-detection parameters."""

import os
import optuna
import logging
from experiments.modular_pipeline import ball
from experiments.evaluation_wrappers.evaluation import load_coco_annotations, get_gt_boxes_for_image, compute_iou, BALL_CATEGORIES
from task1 import process_image

optuna.logging.set_verbosity(optuna.logging.INFO)

IMAGES_DIR = "new"
COCO_JSON_PATH = "new/_annotations.coco.json"
DEBUG_DIR = "eval_output/optuna_debug"
IOU_THRESHOLD = 0.3

print("A carregar COCO annotations...")
coco_images, coco_annotations, categories = load_coco_annotations(COCO_JSON_PATH)
image_files = sorted([f for f in os.listdir(IMAGES_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))])

os.makedirs(DEBUG_DIR, exist_ok=True)

def objective(trial):
    table_params = dict(
        border_expand  = trial.suggest_int("border_expand", 15, 60),
        min_scan_scale = trial.suggest_int("min_scan_scale", 5, 25),   # Procura a partir de X%
        max_scan_scale = trial.suggest_int("max_scan_scale", 100, 200), # Procura até X%
        n_samples      = 20, # Keep fixed so optimization does not become too slow
        inlier_thresh  = trial.suggest_int("inlier_thresh", 1, 5),
        min_offset     = trial.suggest_int("min_offset", 4, 15),
        canny_low      = 30,
        canny_high     = 100,
        method         = 0,
    )

    ball.ELONGATED_SPLIT_ASPECT = trial.suggest_float("ELONGATED_SPLIT_ASPECT", 1.3, 1.8)
    ball.POCKET_REJECT_RADIUS = trial.suggest_float("POCKET_REJECT_RADIUS", 0.5, 0.9)
    ball.POCKET_SHADOW_EDGE_FACTOR = trial.suggest_float("POCKET_SHADOW_EDGE_FACTOR", 0.3, 0.7)
    ball.EDGE_FRAGMENT_REJECT_FACTOR = trial.suggest_float("EDGE_FRAGMENT_REJECT_FACTOR", 0.2, 0.6)

    felt_h_margin = trial.suggest_int("felt_h_margin", 8, 20)
    felt_s_margin = trial.suggest_int("felt_s_margin", 30, 80)
    felt_v_margin = trial.suggest_int("felt_v_margin", 50, 110)
    dark_s_max    = trial.suggest_int("dark_s_max", 30, 100)
    dark_v_max    = trial.suggest_int("dark_v_max", 20, 60)
    
    erode_table   = trial.suggest_int("erode_table", 1, 15, step=2)
    morph_kernel  = trial.suggest_int("morph_kernel", 3, 9, step=2)
    
    area_min = trial.suggest_int("area_min", 100, 300)
    area_max = trial.suggest_int("area_max", 4000, 10000)
    circularity_min = trial.suggest_int("circularity_min", 20, 50)
    aspect_min = trial.suggest_int("aspect_min", 15, 40)
    aspect_max = trial.suggest_int("aspect_max", 150, 400)

    total_tp, total_fp, total_fn = 0, 0, 0

    for fname in image_files:
        gt_boxes_info = get_gt_boxes_for_image(fname, coco_images, coco_annotations)
        if not gt_boxes_info: continue
            
        gt_boxes_info = [a for a in gt_boxes_info if a["category_name"] in BALL_CATEGORIES]
        gt_boxes = [ann["bbox"] for ann in gt_boxes_info]
        image_path = os.path.join(IMAGES_DIR, fname)
        
        try:
            result = process_image(
                image_path, DEBUG_DIR,
                felt_h_margin=felt_h_margin, felt_s_margin=felt_s_margin, felt_v_margin=felt_v_margin,
                dark_s_max=dark_s_max, dark_v_max=dark_v_max, erode_table=erode_table, morph_kernel=morph_kernel,
                area_min=area_min, area_max=area_max, circularity_min=circularity_min,
                aspect_min=aspect_min, aspect_max=aspect_max,
                table_params=table_params # Pass the sampled table parameters here
            )
            pred_boxes = [[b["x"], b["y"], b["w"], b["h"]] for b in result["balls"]]
            
            matched_gt, matched_pred = set(), set()
            for pi, pred in enumerate(pred_boxes):
                best_iou, best_gi = 0, -1
                for gi, gt in enumerate(gt_boxes):
                    if gi in matched_gt: continue
                    iou = compute_iou(pred, gt)
                    if iou > best_iou:
                        best_iou, best_gi = iou, gi
                if best_iou >= IOU_THRESHOLD and best_gi != -1:
                    matched_gt.add(best_gi)
                    matched_pred.add(pi)

            total_tp += len(matched_pred)
            total_fp += len(pred_boxes) - len(matched_pred)
            total_fn += len(gt_boxes) - len(matched_pred)
            
        except Exception as e:
            return 0.0

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall    = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    return (2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0)

if __name__ == "__main__":
    study_name = "pool_ball_god_mode"
    storage_name = "sqlite:///tuning_advanced.db"
    
    print(f"A iniciar Optuna Avançado (Study: {study_name})")
    study = optuna.create_study(study_name=study_name, storage=storage_name, load_if_exists=True, direction="maximize")
    
    study.optimize(objective, n_trials=200, n_jobs=1)
