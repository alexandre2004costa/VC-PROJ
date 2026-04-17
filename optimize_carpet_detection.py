import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import optuna

from table_detect import DEFAULTS, detect_carpet_quad
from table_eval_core import (
    DEFAULT_COCO_PATH,
    MIN_DOT_POINTS,
    get_dot_centers_for_image,
    load_coco_annotations,
    score_detected_carpet,
)


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
DEFAULT_IMAGES_DIR = "development_set" if Path("development_set").is_dir() else "new"
DEFAULT_STUDY_NAME = "carpet_detection_quality"
DEFAULT_STORAGE = "sqlite:///carpet_detection_quality.db"
DEFAULT_BEST_PARAMS_OUT = "output/best_carpet_detection_params.json"
DEFAULT_SCORE_CAP = 0.99
DEFAULT_LOW_SCORE_GAMMA = 3.0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Use Optuna to maximize mean carpet score using only carpet-detection parameters."
    )
    parser.add_argument("--images-dir", default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--coco-json", default=DEFAULT_COCO_PATH)
    parser.add_argument("--study-name", default=DEFAULT_STUDY_NAME)
    parser.add_argument("--storage", default=DEFAULT_STORAGE)
    parser.add_argument("--n-trials", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=None, help="Timeout in seconds.")
    parser.add_argument("--limit", type=int, default=None, help="Only use the first N eligible images.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-images", action="store_true")
    parser.add_argument("--best-params-out", default=DEFAULT_BEST_PARAMS_OUT)
    parser.add_argument("--pruner-startup-trials", type=int, default=10)
    parser.add_argument("--pruner-warmup-images", type=int, default=10)
    parser.add_argument(
        "--score-cap",
        type=float,
        default=DEFAULT_SCORE_CAP,
        help="Per-image carpet scores above this cap stop contributing additional reward.",
    )
    parser.add_argument(
        "--low-score-gamma",
        type=float,
        default=DEFAULT_LOW_SCORE_GAMMA,
        help="Exponent applied below the cap; values >1 penalize low scores more strongly.",
    )
    return parser.parse_args()


def collect_image_paths(images_dir):
    images_path = Path(images_dir)
    if not images_path.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    return sorted(
        path
        for path in images_path.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def load_dataset(images_dir, images_by_key, annotations_by_image, limit=None, cache_images=False):
    records = []
    skipped = []

    for image_path in collect_image_paths(images_dir):
        _, dot_centers = get_dot_centers_for_image(str(image_path), images_by_key, annotations_by_image)
        if dot_centers is None or len(dot_centers) < MIN_DOT_POINTS:
            skipped.append({"image": image_path.name, "reason": "missing_or_insufficient_dot_annotations"})
            continue

        image = None
        if cache_images:
            image = cv2.imread(str(image_path))
            if image is None:
                skipped.append({"image": image_path.name, "reason": "failed_to_load"})
                continue

        records.append({"path": str(image_path), "name": image_path.name, "image": image})
        if limit is not None and len(records) >= limit:
            break

    return records, skipped


def suggest_carpet_params(trial):
    params = DEFAULTS.copy()
    params["felt_lower_h"] = trial.suggest_int("felt_lower_h", 70, 110)
    params["felt_lower_s"] = trial.suggest_int("felt_lower_s", 40, 180)
    params["felt_lower_v"] = trial.suggest_int("felt_lower_v", 20, 120)
    params["felt_upper_h"] = trial.suggest_int("felt_upper_h", 100, 140)
    params["felt_upper_s"] = trial.suggest_int("felt_upper_s", 180, 255)
    params["felt_upper_v"] = trial.suggest_int("felt_upper_v", 180, 255)
    params["felt_close_kernel"] = trial.suggest_int("felt_close_kernel", 3, 31, step=2)
    params["felt_open_kernel"] = trial.suggest_int("felt_open_kernel", 3, 15, step=2)
    # These are later divided by 100.0 in table_detect.py, so 0.01 search steps
    # here allow Optuna to explore two decimal places safely.
    params["contour_area_min_pct"] = trial.suggest_float("contour_area_min_pct", 5.0, 20.0, step=0.01)
    params["contour_area_max_pct"] = trial.suggest_float("contour_area_max_pct", 60.0, 95.0, step=0.01)
    params["contour_solidity_min"] = trial.suggest_float("contour_solidity_min", 40.0, 95.0, step=0.01)
    params["contour_center_margin_pct"] = trial.suggest_float("contour_center_margin_pct", 5.0, 35.0, step=0.01)
    params["contour_poly_epsilon_pct"] = trial.suggest_float("contour_poly_epsilon_pct", 1.0, 8.0, step=0.01)

    if params["felt_upper_h"] <= params["felt_lower_h"]:
        params["felt_upper_h"] = min(179, params["felt_lower_h"] + 1)
    if params["felt_upper_s"] <= params["felt_lower_s"]:
        params["felt_upper_s"] = min(255, params["felt_lower_s"] + 1)
    if params["felt_upper_v"] <= params["felt_lower_v"]:
        params["felt_upper_v"] = min(255, params["felt_lower_v"] + 1)
    if params["contour_area_max_pct"] <= params["contour_area_min_pct"]:
        params["contour_area_max_pct"] = min(99.99, params["contour_area_min_pct"] + 0.01)

    return params


def adjusted_carpet_objective_score(score, score_cap, low_score_gamma):
    capped = min(float(score), float(score_cap))
    if score_cap <= 0.0:
        return capped
    normalized = max(0.0, min(1.0, capped / score_cap))
    return float(score_cap * (normalized ** low_score_gamma))


def evaluate_carpet_params(
    params,
    dataset,
    images_by_key,
    annotations_by_image,
    score_cap,
    low_score_gamma,
    trial=None,
):
    total_images = len(dataset)
    total_carpet = 0.0
    total_adjusted = 0.0
    failures = 0
    first_error = None
    capped_image_count = 0

    for index, record in enumerate(dataset):
        image = record["image"].copy() if record["image"] is not None else cv2.imread(record["path"])
        if image is None:
            failures += 1
            if first_error is None:
                first_error = f"{record['name']}: failed to load image"
            continue

        try:
            pred_carpet, _ = detect_carpet_quad(image.copy(), params)
            if pred_carpet is None:
                raise ValueError("detect_carpet_quad returned an empty quad")

            score_info = score_detected_carpet(
                image_path=record["path"],
                pred_carpet=pred_carpet,
                images_by_key=images_by_key,
                annotations_by_image=annotations_by_image,
            )
            carpet_score = float(score_info["carpet_score"])
            total_carpet += carpet_score
            total_adjusted += adjusted_carpet_objective_score(
                carpet_score,
                score_cap=score_cap,
                low_score_gamma=low_score_gamma,
            )
            if carpet_score >= score_cap:
                capped_image_count += 1
        except Exception as exc:
            failures += 1
            if first_error is None:
                first_error = f"{record['name']}: {exc}"

        if trial is not None:
            processed = index + 1
            trial.report(total_adjusted / processed, step=processed)
            if trial.should_prune():
                if first_error is not None:
                    trial.set_user_attr("first_error", first_error)
                raise optuna.TrialPruned()

    denom = float(total_images) if total_images else 1.0
    return {
        "mean_carpet": total_carpet / denom,
        "mean_adjusted_carpet": total_adjusted / denom,
        "failures": failures,
        "success_rate": (total_images - failures) / denom,
        "first_error": first_error,
        "capped_image_count": capped_image_count,
    }


def save_best_summary(output_path, args, dataset, skipped, best_params, best_trial):
    payload = {
        "study_name": args.study_name,
        "storage": args.storage,
        "images_dir": args.images_dir,
        "coco_json": args.coco_json,
        "score_cap": args.score_cap,
        "low_score_gamma": args.low_score_gamma,
        "eligible_images": len(dataset),
        "skipped_images": skipped,
        "best_value": best_trial.value,
        "best_params": best_params,
        "best_trial_user_attrs": best_trial.user_attrs,
    }
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main():
    args = parse_args()
    optuna.logging.set_verbosity(optuna.logging.INFO)

    images_by_key, annotations_by_image, _ = load_coco_annotations(args.coco_json)
    dataset, skipped = load_dataset(
        images_dir=args.images_dir,
        images_by_key=images_by_key,
        annotations_by_image=annotations_by_image,
        limit=args.limit,
        cache_images=args.cache_images,
    )

    if not dataset:
        raise SystemExit("No eligible images found for carpet optimization.")

    print(f"Loaded {len(dataset)} eligible images from {args.images_dir}")
    print(
        f"Objective: cap per-image carpet scores at {args.score_cap:.3f} "
        f"and penalize lower scores with gamma={args.low_score_gamma:.2f}"
    )
    if skipped:
        print(f"Skipped {len(skipped)} images without usable dot annotations or image data")

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=max(0, args.pruner_startup_trials),
        n_warmup_steps=max(0, args.pruner_warmup_images),
    )
    study = optuna.create_study(
        study_name=args.study_name,
        storage=args.storage,
        load_if_exists=True,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
    )

    def objective(trial):
        params = suggest_carpet_params(trial)
        metrics = evaluate_carpet_params(
            params=params,
            dataset=dataset,
            images_by_key=images_by_key,
            annotations_by_image=annotations_by_image,
            score_cap=args.score_cap,
            low_score_gamma=args.low_score_gamma,
            trial=trial,
        )
        trial.set_user_attr("mean_carpet", metrics["mean_carpet"])
        trial.set_user_attr("mean_adjusted_carpet", metrics["mean_adjusted_carpet"])
        trial.set_user_attr("failures", metrics["failures"])
        trial.set_user_attr("success_rate", metrics["success_rate"])
        trial.set_user_attr("capped_image_count", metrics["capped_image_count"])
        if metrics["first_error"] is not None:
            trial.set_user_attr("first_error", metrics["first_error"])
        return metrics["mean_adjusted_carpet"]

    study.optimize(objective, n_trials=args.n_trials, timeout=args.timeout, n_jobs=1)

    best_trial = study.best_trial
    best_params = DEFAULTS.copy()
    best_params.update(best_trial.params)

    print("\nBest trial")
    print(f"  mean_adjusted_carpet: {best_trial.value:.4f}")
    print(f"  mean_carpet:          {best_trial.user_attrs.get('mean_carpet', 0.0):.4f}")
    print(f"  capped_images:        {best_trial.user_attrs.get('capped_image_count', 0)} / {len(dataset)}")
    print(f"  failures:     {best_trial.user_attrs.get('failures', 0)}")
    if "first_error" in best_trial.user_attrs:
        print(f"  first_error:  {best_trial.user_attrs['first_error']}")

    print("\nBest params")
    for key in sorted(best_trial.params):
        print(f"  {key}: {best_params[key]}")

    save_best_summary(args.best_params_out, args, dataset, skipped, best_params, best_trial)
    print(f"\nSaved best-trial summary to {args.best_params_out}")


if __name__ == "__main__":
    main()
