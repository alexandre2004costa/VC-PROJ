import cv2
import os
from pathlib import Path
from ultralytics import YOLO

# Importamos o ficheiro task1 original inteiro
import task1

print("A carregar a Besta (YOLOv8m Treinado)...")
# ATENÇÃO: Confirma se este é o caminho correto do teu best.pt
YOLO_MODEL = YOLO("runs/detect/output/phase1_yolo/yolov8m_1class_heavy_aug/weights/best.pt")

def hybrid_detect_ball_numbers(image_path, debug_dir=task1.DEFAULT_DEBUG_DIR, top_view_dir=None):
    """A nossa versão artilhada do detetor que usa o YOLO em vez de máscaras."""
    task1.ensure_dir(debug_dir)
    
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")

    base = os.path.basename(image_path)
    name, ext = os.path.splitext(base)
    if ext == "":
        ext = ".png"

    # 1. O YOLO (Caçador) encontra as bolas instantaneamente
    results = YOLO_MODEL(image, verbose=False, conf=0.79)[0]
    
    predictions = []
    idx = 1
    for box in results.boxes:
        # Extrair as coordenadas da caixa detetada
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
        w, h = x2 - x1, y2 - y1

        if w < 5 or h < 5:
            continue

        # Recortar a bola
        ball_crop = image[y1:y2, x1:x2]
        
        # 2. O Inspetor do task1 descobre qual é a cor e o número
        try:
            cls = task1.classify_ball_number(ball_crop)
            predictions.append({
                "id": idx,
                "x": x1, "y": y1, "w": w, "h": h,
                "cx": x1 + w//2, "cy": y1 + h//2,
                "family": cls["family"],
                "family_confidence": cls["family_confidence"],
                "color": cls["color"],
                "color_confidence": cls["color_confidence"],
                "number": cls["number"],
                "confidence": cls["confidence"],
                "_features": cls["features"],
            })
            idx += 1
        except Exception:
            continue

    # 3. Aplicamos as regras da task1 (ex: não deixar haver duas bolas pretas 8)
    task1.apply_number_consistency(predictions)

    # Limpar as features gigantes antes de imprimir
    for pred in predictions:
        pred.pop("_features", None)
        pred.pop("_geometry_score", None)

    # Gravar as imagens de debug com as caixas
    debug_image = task1.draw_predictions(image, predictions)
    debug_path = os.path.join(debug_dir, f"{name}_hybrid_debug{ext}")
    cv2.imwrite(debug_path, debug_image)

    return {
        "image_path": str(image_path),
        "num_balls": len(predictions),
        "balls": predictions,
    }

# 4. O TRUQUE DE MESTRE (MONKEY PATCHING)
# Substituímos a função clássica do vosso ficheiro pela nossa versão Híbrida.
task1.detect_ball_numbers = hybrid_detect_ball_numbers

def main():
    print("\n=== RESULTADOS FINAIS DA PIPELINE HÍBRIDA (YOLO + TASK1) ===\n")
    
    # Criamos os argumentos que o run_professor_metrics espera receber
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
        
    # Corremos a avaliação!
    task1.run_professor_metrics(DummyArgs())

if __name__ == "__main__":
    main()