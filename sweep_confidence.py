import os
import contextlib
import io
from ultralytics import YOLO
import task1

# Vamos redirecionar os prints pesados do task1 para não inundar o terminal
import sys

# 1. Carregar a Besta apenas uma vez para não perder tempo
print("A carregar a Besta (YOLOv8m Treinado)...")
YOLO_MODEL = YOLO("runs/detect/output/phase1_yolo/yolov8m_1class_heavy_aug/weights/best.pt")

def run_sweep():
    # As confianças que queremos testar
    confidence_levels = [x / 100 for x in range(50, 101)]
    
    # Dicionário para guardar as métricas de cada teste
    results_by_conf = {}

    for conf in confidence_levels:
        print(f"\n--- A testar Confiança YOLO: {conf:.2f} ---")
        
        # 2. Re-declarar a função com a confiança atual (Closure)
        def current_hybrid_detect(image_path, debug_dir=task1.DEFAULT_DEBUG_DIR, top_view_dir=None):
            task1.ensure_dir(debug_dir)
            image = cv2.imread(str(image_path))
            if image is None: return {"num_balls": 0, "balls": []}

            # O YOLO usa a confiança desta iteração do loop!
            results = YOLO_MODEL(image, verbose=False, conf=conf)[0]
            
            predictions = []
            idx = 1
            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
                w, h = x2 - x1, y2 - y1

                # Filtro Geométrico (Ignorar reflexos e poeiras minúsculas)
                if w < 15 or h < 15:
                    continue

                ball_crop = image[y1:y2, x1:x2]
                try:
                    cls = task1.classify_ball_number(ball_crop)
                    predictions.append({
                        "id": idx, "x": x1, "y": y1, "w": w, "h": h,
                        "cx": x1 + w//2, "cy": y1 + h//2,
                        "family": cls["family"], "family_confidence": cls["family_confidence"],
                        "color": cls["color"], "color_confidence": cls["color_confidence"],
                        "number": cls["number"], "confidence": cls["confidence"],
                        "_features": cls["features"],
                    })
                    idx += 1
                except Exception:
                    continue

            task1.apply_number_consistency(predictions)
            return {"image_path": str(image_path), "num_balls": len(predictions), "balls": predictions}

        # Aplicar o Monkey Patch com a função atual
        task1.detect_ball_numbers = current_hybrid_detect
        import cv2 # re-import no scope local por segurança
        
        class DummyArgs:
            images_dir = "development_set"
            coco_json = "new/_annotations.coco.json"
            iou_threshold = 0.3
            class_mode = "family-from-number" 
            iou_average = "all-gt"
            verbose = False
            compare_baseline = False # Desligamos para não imprimir a tabela gigante
            debug_dir = f"eval_output/sweep/conf_{conf:.2f}"
            limit = None

        # Correr e capturar o output da função original
        f = io.StringIO()
        with contextlib.redirect_stdout(f):
            task1.run_professor_metrics(DummyArgs())
        output = f.getvalue()

        # Extrair as métricas do texto (Quick & Dirty parsing)
        mae = float([line for line in output.split('\n') if "Ball Count MAE" in line][0].split(":")[-1].strip())
        correct = float([line for line in output.split('\n') if "correctly classified" in line][0].split(":")[-1].strip())
        iou = float([line for line in output.split('\n') if "BBox Detection IOU" in line][0].split(":")[-1].strip())
        
        results_by_conf[conf] = {"MAE": mae, "Color_Acc": correct, "IOU": iou}
        print(f"Resultado -> MAE: {mae:.4f} | Precisão Cor: {correct:.2f}% | IOU: {iou:.2f}%")

    # 3. Imprimir a tabela final para encontrares o Vencedor!
    print("\n================ RESUMO DO SWEEP ================")
    print(f"{'Confiança':<12} | {'MAE (Erro Count) ↓':<18} | {'Precisão Cor ↑':<18} | {'IOU ↑':<10}")
    print("-" * 65)
    for conf, metrics in results_by_conf.items():
        print(f"{conf:<12.2f} | {metrics['MAE']:<18.4f} | {metrics['Color_Acc']:<18.4f} | {metrics['IOU']:<10.4f}")
    
    best_conf = min(results_by_conf.items(), key=lambda x: x[1]['MAE'])
    print(f"\n🏆 O VENCEDOR É: Confiança {best_conf[0]:.2f} com MAE de {best_conf[1]['MAE']:.4f}")

if __name__ == "__main__":
    run_sweep()