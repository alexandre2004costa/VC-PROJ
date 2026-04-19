"""Build hue-histogram color prototypes from labeled ball crops/images."""

import argparse
import json
import os
from typing import Dict, List, Optional

import cv2
import numpy as np

from experiments.modular_pipeline.ball_number_detect import summarize_ball_roi

DEFAULT_INPUT_DIR = "color_prototypes"
DEFAULT_OUTPUT_JSON = "output/color_hist_prototypes.json"
VALID_COLORS = ["yellow", "blue", "red", "purple", "orange", "green", "maroon"]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def collect_images(folder: str) -> List[str]:
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    if not os.path.isdir(folder):
        return []
    return [
        os.path.join(folder, name)
        for name in sorted(os.listdir(folder))
        if name.lower().endswith(exts)
    ]


def normalize_hist(hist: np.ndarray) -> np.ndarray:
    hist = hist.astype(np.float32).reshape(-1, 1)
    if float(hist.max()) > 0.0:
        cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def extract_hist_from_image(image_path: str) -> Optional[np.ndarray]:
    image = cv2.imread(image_path)
    if image is None:
        return None

    features = summarize_ball_roi(image)
    if not features:
        return None

    hist = features.get("hue_hist")
    if hist is None:
        return None

    hist = normalize_hist(hist)
    if hist.shape[0] != 180:
        return None

    return hist


def build_color_prototypes(input_dir: str) -> Dict[str, List[List[float]]]:
    prototypes: Dict[str, List[List[float]]] = {}

    for color in VALID_COLORS:
        folder = os.path.join(input_dir, color)
        image_paths = collect_images(folder)
        color_hists: List[List[float]] = []

        print(f"\n[{color}]")
        print(f"  folder: {folder}")
        print(f"  images found: {len(image_paths)}")

        for image_path in image_paths:
            hist = extract_hist_from_image(image_path)
            if hist is None:
                print(f"  skipped: {os.path.basename(image_path)}")
                continue

            color_hists.append([float(x) for x in hist.flatten()])

        print(f"  valid histograms: {len(color_hists)}")

        if color_hists:
            prototypes[color] = color_hists

    return prototypes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build real hue-histogram prototypes for pool/snooker ball colors."
    )
    parser.add_argument(
        "--input-dir",
        default=DEFAULT_INPUT_DIR,
        help="Folder with one subfolder per color: yellow, blue, red, purple, orange, green, maroon.",
    )
    parser.add_argument(
        "--output-json",
        default=DEFAULT_OUTPUT_JSON,
        help="Where to save the histogram prototypes JSON.",
    )
    args = parser.parse_args()

    ensure_dir(os.path.dirname(args.output_json) or ".")
    prototypes = build_color_prototypes(args.input_dir)

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(prototypes, f, indent=2)

    print("\nSaved prototypes to:", args.output_json)
    print("Colors saved:", ", ".join(sorted(prototypes.keys())) if prototypes else "(none)")


if __name__ == "__main__":
    main()
