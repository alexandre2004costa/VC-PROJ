from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "support" / "models" / "yolov8m.pt"


def main() -> None:
    print("Starting YOLO training.")

    model = YOLO(str(MODEL_PATH))

    model.train(
        data="path/to/unified_dataset.yaml",
        epochs=100,
        imgsz=960,
        batch=16,
        device=0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=25.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        flipud=0.5,
        mosaic=1.0,
        mixup=0.1,
        project="output/task3_cluster",
        name="yolov8m_1class_heavy_aug",
        exist_ok=True,
    )

    print("Training finished. Check 'output/task3_cluster/yolov8m_1class_heavy_aug'.")


if __name__ == "__main__":
    main()
