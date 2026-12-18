from __future__ import annotations

import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def merge_datasets() -> None:
    print("Building unified single-class dataset.")
    source_dirs = {
        "princ": ROOT / "datasets" / "dataset_principal" / "8-Ball Pool.yolov8",
        "ext1": ROOT / "datasets" / "dataset_extra_1" / "Pool Billiard.yolov8",
    }
    target_dir = ROOT / "datasets" / "yolo_unified"
    splits = ["train", "valid", "test"]

    for split in splits:
        (target_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (target_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    converted_boxes = 0
    for prefix, base_dir in source_dirs.items():
        if not base_dir.exists():
            print(f"Warning: missing source directory {base_dir}")
            continue

        for split in splits:
            image_dir = base_dir / split / "images"
            label_dir = base_dir / split / "labels"
            if not image_dir.exists() or not label_dir.exists():
                continue

            for image_path in image_dir.iterdir():
                if not image_path.is_file():
                    continue

                target_image = target_dir / split / "images" / f"{prefix}_{image_path.name}"
                shutil.copy2(image_path, target_image)

                label_path = label_dir / f"{image_path.stem}.txt"
                target_label = target_dir / split / "labels" / f"{prefix}_{image_path.stem}.txt"
                if not label_path.exists():
                    continue

                with label_path.open("r", encoding="utf-8") as source_handle, target_label.open("w", encoding="utf-8") as target_handle:
                    for line in source_handle:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            target_handle.write(f"0 {parts[1]} {parts[2]} {parts[3]} {parts[4]}\n")
                            converted_boxes += 1

    print(f"Done. Converted {converted_boxes} boxes.")


if __name__ == "__main__":
    merge_datasets()
