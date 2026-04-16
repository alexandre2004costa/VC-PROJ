import os
import optuna
import logging
import math
import numpy as np
import cv2

# Importamos o teu detetor e o avaliador
import ball_number_detect
from ball_number_eval import evaluate_dataset

optuna.logging.set_verbosity(optuna.logging.INFO)

IMAGES_DIR = "new"
COCO_JSON_PATH = "new/_annotations.coco.json"
DEBUG_DIR = "eval_output/optuna_classifier"

def objective(trial):
    # 1. PARÂMETROS DO HISTOGRAMA (Cor)
    std_dev_hue = trial.suggest_float("std_dev_hue", 10.0, 30.0)
    v_split = trial.suggest_float("v_split", 80.0, 120.0)
    
    # 2. PARÂMETROS DE FAMÍLIA (Lisa vs Listrada)
    # Vamos permitir ao Optuna ajustar a confiança e os scores que forçam a troca entre Lisa e Listrada
    override_confidence = trial.suggest_float("override_conf", 0.30, 0.70)
    override_score = trial.suggest_float("override_score", 0.05, 0.40)
    disagree_score = trial.suggest_float("disagree_score", 0.01, 0.15)
    
    # 3. INJETAR OS VALORES NO ball_number_detect.py
    ball_number_detect.SOLID_STRIPED_OVERRIDE_CONFIDENCE = override_confidence
    ball_number_detect.SOLID_STRIPED_OVERRIDE_SCORE = override_score
    ball_number_detect.SOLID_STRIPED_DISAGREE_SCORE = disagree_score
    
    # Reconstruir os histogramas ideais com o novo std_dev
    def temp_create_ideal_hist(target_hue):
        ideal = np.zeros((180, 1), dtype=np.float32)
        for i in range(180):
            dist = min(abs(i - target_hue), 180 - abs(i - target_hue))
            ideal[i] = math.exp(- (dist ** 2) / (2 * (std_dev_hue ** 2))) 
        cv2.normalize(ideal, ideal, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        return ideal
        
    ball_number_detect.IDEAL_HISTS = {color: temp_create_ideal_hist(hue) for color, hue in ball_number_detect.CANONICAL_HUES.items()}
    ball_number_detect.IDEAL_HISTS["red"] = temp_create_ideal_hist(0.0)
    ball_number_detect.IDEAL_HISTS["maroon"] = temp_create_ideal_hist(170.0)

    # 4. AVALIAR O DATASET INTEIRO
    try:
        # Corremos a tua pipeline de avaliação que retorna as métricas
        stats = evaluate_dataset(
            images_dir=IMAGES_DIR,
            coco_json_path=COCO_JSON_PATH,
            debug_dir=DEBUG_DIR,
            iou_threshold=0.3
        )
        # Queremos MAXIMIZAR o F1 Score da Família (Family F1)
        return stats["family_f1"]
    except Exception as e:
        return 0.0

if __name__ == "__main__":
    study_name = "pool_ball_classifier"
    storage_name = "sqlite:///tuning_classifier.db"
    
    print(f"A iniciar Optuna para Classificação de Cor/Família (Study: {study_name})")
    
    study = optuna.create_study(
        study_name=study_name, 
        storage=storage_name, 
        load_if_exists=True, 
        direction="maximize"
    )
    
    # Executa 100 tentativas
    study.optimize(objective, n_trials=100, n_jobs=1)
    
    print("\n--- Otimização Concluída ---")
    print(f"Melhor Family F1-Score: {study.best_value:.4f}")
    print("Melhores Parâmetros:")
    for key, value in study.best_params.items():
        print(f"    {key}: {value}")