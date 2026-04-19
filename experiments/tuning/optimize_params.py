"""Legacy Optuna search for base detector thresholds."""

import os
import optuna
import logging
from experiments.evaluation_wrappers.evaluation import load_coco_annotations, get_gt_boxes_for_image, compute_iou, BALL_CATEGORIES
from task1 import process_image

optuna.logging.set_verbosity(optuna.logging.INFO)

IMAGES_DIR = "new"
COCO_JSON_PATH = "new/_annotations.coco.json"
DEBUG_DIR = "eval_output/optuna_debug"  # Dir temporário para os outputs do task1
IOU_THRESHOLD = 0.3

print("A carregar COCO annotations...")
coco_images, coco_annotations, categories = load_coco_annotations(COCO_JSON_PATH)
image_files = sorted([f for f in os.listdir(IMAGES_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))])

os.makedirs(DEBUG_DIR, exist_ok=True)

def objective(trial):
    """
    Função objetivo que o Optuna vai tentar MAXIMIZAR.
    Vamos sugerir valores para os hiperparâmetros e retornar a métrica F1-Score.
    """
    felt_h_margin = trial.suggest_int("felt_h_margin", 2, 25)
    felt_s_margin = trial.suggest_int("felt_s_margin", 20, 80)
    felt_v_margin = trial.suggest_int("felt_v_margin", 30, 120)
    dark_s_max    = trial.suggest_int("dark_s_max", 30, 100)
    dark_v_max    = trial.suggest_int("dark_v_max", 15, 60)
    
    erode_table   = trial.suggest_int("erode_table", 1, 25, step=2)
    morph_kernel  = trial.suggest_int("morph_kernel", 3, 15, step=2)
    
    area_min = trial.suggest_int("area_min", 50, 400)
    area_max = trial.suggest_int("area_max", 3000, 10000)
    
    circularity_min = trial.suggest_int("circularity_min", 20, 80)
    
    aspect_min = trial.suggest_int("aspect_min", 10, 80)
    aspect_max = trial.suggest_int("aspect_max", 150, 600)

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for fname in image_files:
        gt_boxes_info = get_gt_boxes_for_image(fname, coco_images, coco_annotations)
        if not gt_boxes_info:
            continue
            
        gt_boxes_info = [a for a in gt_boxes_info if a["category_name"] in BALL_CATEGORIES]
        gt_boxes = [ann["bbox"] for ann in gt_boxes_info]
        
        image_path = os.path.join(IMAGES_DIR, fname)
        
        try:
            result = process_image(
                image_path, DEBUG_DIR,
                felt_h_margin=felt_h_margin,
                felt_s_margin=felt_s_margin,
                felt_v_margin=felt_v_margin,
                dark_s_max=dark_s_max,
                dark_v_max=dark_v_max,
                erode_table=erode_table,
                morph_kernel=morph_kernel,
                area_min=area_min,
                area_max=area_max,
                circularity_min=circularity_min,
                aspect_min=aspect_min,
                aspect_max=aspect_max
            )
            pred_boxes = [[b["x"], b["y"], b["w"], b["h"]] for b in result["balls"]]
            
            matched_gt = set()
            matched_pred = set()

            for pi, pred in enumerate(pred_boxes):
                best_iou, best_gi = 0, -1
                for gi, gt in enumerate(gt_boxes):
                    if gi in matched_gt:
                        continue
                    iou = compute_iou(pred, gt)
                    if iou > best_iou:
                        best_iou, best_gi = iou, gi
                if best_iou >= IOU_THRESHOLD and best_gi != -1:
                    matched_gt.add(best_gi)
                    matched_pred.add(pi)

            tp = len(matched_pred)
            fp = len(pred_boxes) - tp
            fn = len(gt_boxes) - tp
            
            total_tp += tp
            total_fp += fp
            total_fn += fn
            
        except Exception as e:
            return 0.0

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall    = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1        = (2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0)

    trial.set_user_attr("precision", precision)
    trial.set_user_attr("recall", recall)

    return f1

if __name__ == "__main__":
    study_name = "pool_ball_detection"
    storage_name = "sqlite:///tuning.db"
    
    print(f"A iniciar Optuna (Study: {study_name})")
    print("Dica: Podes correr este script em vários terminais/nós do cluster em simultâneo!")
    
    study = optuna.create_study(
        study_name=study_name,
        storage=storage_name,
        load_if_exists=True,
        direction="maximize" # Queremos maximizar o F1-Score
    )
    
    study.optimize(objective, n_trials=500, n_jobs=1)
    
    print("\n--- Otimização Concluída ---")
    print(f"Melhor F1-Score: {study.best_value:.4f}")
    print("Melhores Parâmetros:")
    for key, value in study.best_params.items():
        print(f"    {key}: {value}")
