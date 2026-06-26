from __future__ import annotations

import sys
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision import models, transforms


ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = ROOT / "support" / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from train_task2_cnn import YoloUnifiedCountDataset


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(torch.load(ROOT / "output" / "task2_cnn" / "best_count_regressor.pth", map_location=device))
    model = model.to(device)
    model.eval()

    val_transforms = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    dataset = YoloUnifiedCountDataset(str(ROOT / "datasets" / "yolo_unified"), split="valid", transform=val_transforms)

    output_dir = ROOT / "eval_output" / "task2_cnn_visual"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Writing annotated images to: {output_dir}")

    for idx in range(len(dataset)):
        item = dataset.samples[idx]
        img_path = item["path"]
        real_count = item["count"]

        img_pil = Image.open(img_path).convert("RGB")
        input_tensor = val_transforms(img_pil).unsqueeze(0).to(device)

        with torch.no_grad():
            pred_count = model(input_tensor).item()

        img_cv = cv2.imread(img_path)

        gt_text = f"GT: {int(real_count)} balls"
        pred_text = f"Pred: {pred_count:.2f} (-> {round(pred_count)})"

        cv2.rectangle(img_cv, (0, 0), (550, 90), (0, 0, 0), -1)
        cv2.putText(img_cv, gt_text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(img_cv, pred_text, (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        filename = Path(img_path).name
        cv2.imwrite(str(output_dir / f"pred_{filename}"), img_cv)

    print(f"Done. Saved {len(dataset)} images.")


if __name__ == "__main__":
    main()
