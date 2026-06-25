import os
import shutil


def unificar_datasets():
    print("Building unified single-class dataset.")

    source_dirs = {
        "princ": "datasets/dataset_principal/8-Ball Pool.yolov8",
        "ext1": "datasets/dataset_extra_1/Pool Billiard.yolov8",
    }

    target_dir = "datasets/yolo_unified"
    splits = ["train", "valid", "test"]

    for split in splits:
        os.makedirs(f"{target_dir}/{split}/images", exist_ok=True)
        os.makedirs(f"{target_dir}/{split}/labels", exist_ok=True)

    converted_boxes = 0

    for prefix, base_dir in source_dirs.items():
        if not os.path.exists(base_dir):
            print(f"Warning: missing source directory {base_dir}")
            continue

        for split in splits:
            img_dir = os.path.join(base_dir, split, "images")
            lbl_dir = os.path.join(base_dir, split, "labels")

            if not os.path.exists(img_dir) or not os.path.exists(lbl_dir):
                continue

            for filename in os.listdir(img_dir):
                new_name = f"{prefix}_{filename}"
                source_img = os.path.join(img_dir, filename)
                target_img = os.path.join(target_dir, split, "images", new_name)
                shutil.copy2(source_img, target_img)

                txt_name = filename.rsplit(".", 1)[0] + ".txt"
                source_txt = os.path.join(lbl_dir, txt_name)
                target_txt = os.path.join(target_dir, split, "labels", f"{prefix}_{txt_name}")

                if os.path.exists(source_txt):
                    with open(source_txt, "r", encoding="utf-8") as f_in, open(target_txt, "w", encoding="utf-8") as f_out:
                        for line in f_in:
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                f_out.write(f"0 {parts[1]} {parts[2]} {parts[3]} {parts[4]}\n")
                                converted_boxes += 1

    print(f"Done. Converted {converted_boxes} boxes.")


if __name__ == "__main__":
    unificar_datasets()
