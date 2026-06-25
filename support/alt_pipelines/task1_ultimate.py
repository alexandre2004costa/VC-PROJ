import cv2
import os
import json
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from ultralytics import YOLO

import task1

def main():
    print("==================================================")
    print(" Loading Task 1 hybrid pipeline (YOLOv8 + ResNet18)")
    print("==================================================\n")
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    yolo_model = YOLO("runs/detect/output/phase1_yolo/yolov8m_1class_heavy_aug/weights/best.pt")

    with open('output/phase2_classifier/class_names.json', 'r') as f:
        class_names = json.load(f)
        
    num_classes = len(class_names)
    resnet_model = models.resnet18(weights=None)
    resnet_model.fc = nn.Linear(resnet_model.fc.in_features, num_classes)
    resnet_model.load_state_dict(torch.load('output/phase2_classifier/best_resnet.pth', map_location=device, weights_only=True))
    resnet_model = resnet_model.to(device)
    resnet_model.eval()

    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    def ultimate_pipeline(image_path, debug_dir=task1.DEFAULT_DEBUG_DIR, top_view_dir=None):
        task1.ensure_dir(debug_dir)
        image = cv2.imread(str(image_path))
        if image is None: return {"num_balls": 0, "balls": []}

        results = yolo_model(image, verbose=False, conf=0.79)[0]
        
        predictions = []
        idx = 1
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
            w, h = x2 - x1, y2 - y1

            if w < 15 or h < 15: continue

            ball_crop = image[y1:y2, x1:x2]
            
            ball_rgb = cv2.cvtColor(ball_crop, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(ball_rgb)
            
            input_tensor = transform(pil_img).unsqueeze(0).to(device)
            
            with torch.no_grad():
                outputs = resnet_model(input_tensor)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                conf, preds = torch.max(probs, 1)
                
            predicted_class = class_names[preds.item()]
            confidence = conf.item()

            number = 0
            if predicted_class == "Black": number = 8
            elif predicted_class == "Solid": number = 1
            elif predicted_class == "Striped": number = 9
            elif predicted_class == "Cue": number = 0
            
            predictions.append({
                "id": idx, "x": x1, "y": y1, "w": w, "h": h,
                "cx": x1 + w//2, "cy": y1 + h//2,
                "family": predicted_class, 
                "family_confidence": confidence,
                "color": predicted_class,
                "color_confidence": confidence,
                "number": number, 
                "confidence": confidence
            })
            idx += 1

        task1.apply_number_consistency(predictions)
        
        base = os.path.basename(image_path)
        name, ext = os.path.splitext(base)
        debug_image = task1.draw_predictions(image, predictions)
        cv2.imwrite(os.path.join(debug_dir, f"{name}_ultimate{ext}"), debug_image)

        return {"image_path": str(image_path), "num_balls": len(predictions), "balls": predictions}

    task1.detect_ball_numbers = ultimate_pipeline
    
    print("\nRunning evaluation on the development set...")
    class DummyArgs:
        images_dir = "development_set"
        coco_json = "new/_annotations.coco.json"
        iou_threshold = 0.3
        class_mode = "family"
        iou_average = "all-gt"
        verbose = False
        compare_baseline = True
        debug_dir = "eval_output/ultimate_pipeline"
        limit = None

    task1.run_professor_metrics(DummyArgs())

if __name__ == "__main__":
    main()
