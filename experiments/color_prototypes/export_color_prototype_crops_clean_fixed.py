"""Export and filter ball crops used to build color prototype histograms."""

import argparse
import os
from typing import Dict, List, Tuple

import cv2

from experiments.modular_pipeline.ball_number_detect import (
    collect_images,
    detect_ball_numbers,
    score_ball_color_candidates,
    summarize_ball_roi,
)

DEFAULT_INPUTS = ["new"]
DEFAULT_OUTPUT_DIR = "color_prototypes_clean"
VALID_COLORS = ["yellow", "blue", "red", "purple", "orange", "green", "maroon"]
VALID_FAMILIES = {"Solid", "Striped"}


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def crop_ball_roi(image, ball, padding=4):
    h, w = image.shape[:2]
    x1 = max(0, int(ball["x"]) - padding)
    y1 = max(0, int(ball["y"]) - padding)
    x2 = min(w, int(ball["x"] + ball["w"]) + padding)
    y2 = min(h, int(ball["y"] + ball["h"]) + padding)
    return image[y1:y2, x1:x2]


def save_crop(output_dir: str, color: str, image_name: str, ball: dict, crop, color_margin: float) -> None:
    folder = os.path.join(output_dir, color)
    ensure_dir(folder)

    stem, _ = os.path.splitext(os.path.basename(image_name))
    filename = (
        f"{stem}_id{ball.get('id', 0)}"
        f"_fam-{ball.get('family', 'unk')}"
        f"_num-{ball.get('number', 'x')}"
        f"_fconf-{ball.get('family_confidence', 0):.3f}"
        f"_cconf-{ball.get('color_confidence', 0):.3f}"
        f"_margin-{color_margin:.3f}.png"
    )
    out_path = os.path.join(folder, filename)
    cv2.imwrite(out_path, crop)


def get_top2_color_scores_from_crop(crop, family_hint: str) -> Tuple[str, float, float]:
    features = summarize_ball_roi(crop)
    if not features:
        return "", 0.0, 0.0

    try:
        scores: Dict[str, float] = score_ball_color_candidates(features, family_hint=family_hint)
    except TypeError:
        scores = score_ball_color_candidates(features)

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if not ranked:
        return "", 0.0, 0.0

    best_color, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    return best_color, float(best_score), float(second_score)


def keep_only_best_per_number(candidates: List[dict]) -> List[dict]:
    best_by_key: Dict[Tuple[str, int], dict] = {}
    for item in candidates:
        key = (item["image_path"], int(item["ball"]["number"]))
        current = best_by_key.get(key)
        if current is None or item["rank_score"] > current["rank_score"]:
            best_by_key[key] = item
    return list(best_by_key.values())


def export_color_prototypes(
    inputs: List[str],
    output_dir: str,
    debug_dir: str,
    min_color_conf: float,
    min_family_conf: float,
    min_margin: float,
    solids_only: bool,
    one_per_number_per_image: bool,
) -> None:
    ensure_dir(output_dir)
    for color in VALID_COLORS:
        ensure_dir(os.path.join(output_dir, color))

    image_paths = collect_images(inputs)
    if not image_paths:
        raise SystemExit("No images found.")

    total_saved = 0

    for image_path in image_paths:
        print(f"Processing {image_path}")
        image = cv2.imread(image_path)
        if image is None:
            print("  failed to read image")
            continue

        result = detect_ball_numbers(image_path, debug_dir=debug_dir)
        candidates = []

        for ball in result["balls"]:
            family = ball.get("family")
            color = ball.get("color")
            number = ball.get("number")
            family_conf = float(ball.get("family_confidence", 0.0))
            color_conf = float(ball.get("color_confidence", 0.0))

            if family not in VALID_FAMILIES:
                continue
            if solids_only and family != "Solid":
                continue
            if color not in VALID_COLORS:
                continue
            if number is None:
                continue
            if family_conf < min_family_conf:
                continue
            if color_conf < min_color_conf:
                continue

            crop = crop_ball_roi(image, ball, padding=4)
            if crop.size == 0:
                continue

            best_color, best_score, second_score = get_top2_color_scores_from_crop(crop, family_hint=family)
            if best_color != color:
                continue

            margin = best_score - second_score
            if margin < min_margin:
                continue

            candidates.append(
                {
                    "image_path": image_path,
                    "ball": ball,
                    "crop": crop,
                    "margin": margin,
                    "rank_score": 0.7 * color_conf + 0.3 * margin,
                }
            )

        if one_per_number_per_image:
            candidates = keep_only_best_per_number(candidates)

        saved_this_image = 0
        for item in candidates:
            save_crop(
                output_dir=output_dir,
                color=item["ball"]["color"],
                image_name=image_path,
                ball=item["ball"],
                crop=item["crop"],
                color_margin=item["margin"],
            )
            saved_this_image += 1
            total_saved += 1

        print(f"  saved crops: {saved_this_image}")

    print("\nDone.")
    print(f"Output folder: {output_dir}")
    print(f"Total crops saved: {total_saved}")
    for color in VALID_COLORS:
        count = len([
            name for name in os.listdir(os.path.join(output_dir, color))
            if name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp"))
        ])
        print(f"  {color}: {count}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export cleaner candidate ball crops into color folders for prototype building."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        default=DEFAULT_INPUTS,
        help="Image files or folders. Defaults to ./new",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Output folder with one subfolder per color.",
    )
    parser.add_argument(
        "--debug-dir",
        default="output/ball_number_debug_clean_prototypes",
        help="Debug directory used by the detector.",
    )
    parser.add_argument(
        "--min-color-conf",
        type=float,
        default=0.60,
        help="Minimum color confidence required to export a crop.",
    )
    parser.add_argument(
        "--min-family-conf",
        type=float,
        default=0.55,
        help="Minimum family confidence required to export a crop.",
    )
    parser.add_argument(
        "--min-margin",
        type=float,
        default=0.04,
        help="Minimum gap between the best and second-best color score.",
    )
    parser.add_argument(
        "--solids-only",
        action="store_true",
        help="Export only Solid balls for cleaner prototypes.",
    )
    parser.add_argument(
        "--allow-multiple-per-number",
        action="store_true",
        help="Allow multiple crops with the same number in the same image.",
    )
    args = parser.parse_args()

    export_color_prototypes(
        inputs=args.inputs,
        output_dir=args.output_dir,
        debug_dir=args.debug_dir,
        min_color_conf=args.min_color_conf,
        min_family_conf=args.min_family_conf,
        min_margin=args.min_margin,
        solids_only=args.solids_only,
        one_per_number_per_image=not args.allow_multiple_per_number,
    )


if __name__ == "__main__":
    main()
