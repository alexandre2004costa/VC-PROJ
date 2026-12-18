from __future__ import annotations

import json
import random
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[2]


def generate_split_crops(
    json_path: Path,
    image_dirs: list[Path],
    output_base_dir: Path,
    split_ratio: float = 0.8,
) -> None:
    print(f"Reading annotations from: {json_path}")
    with json_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    categories = {cat["id"]: cat["name"] for cat in data["categories"]}
    for split in ["train", "val"]:
        for category_name in categories.values():
            (output_base_dir / split / category_name).mkdir(parents=True, exist_ok=True)

    images_by_id = {img["id"]: img["file_name"] for img in data["images"]}
    saved_crops = {"train": 0, "val": 0}

    for annotation in data["annotations"]:
        category_name = categories[annotation["category_id"]]
        image_name = images_by_id[annotation["image_id"]]
        image_path = next((directory / image_name for directory in image_dirs if (directory / image_name).exists()), None)
        if image_path is None:
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            continue

        x, y, width, height = (int(float(value)) for value in annotation["bbox"])
        x = max(0, x)
        y = max(0, y)
        x2 = min(image.shape[1], x + width)
        y2 = min(image.shape[0], y + height)
        if x2 - x <= 5 or y2 - y <= 5:
            continue

        crop = image[y:y2, x:x2]
        split = "train" if random.random() < split_ratio else "val"
        crop_name = f"{Path(image_name).stem}_{annotation['id']}.jpg"
        output_path = output_base_dir / split / category_name / crop_name
        cv2.imwrite(str(output_path), crop)
        saved_crops[split] += 1

    print(f"Crops written to: {output_base_dir}")
    print(f"  Train: {saved_crops['train']} balls")
    print(f"  Val:   {saved_crops['val']} balls")


if __name__ == "__main__":
    random.seed(42)
    generate_split_crops(
        ROOT / "new" / "_annotations.coco.json",
        [ROOT / "new", ROOT / "development_set"],
        ROOT / "datasets" / "classifier_data",
    )
