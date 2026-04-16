import argparse
import json
import warnings
from pathlib import Path

import cv2
import numpy as np

try:
    import optuna
except ModuleNotFoundError:
    optuna = None

from table_detect import DEFAULTS, RATIO_TRACKBAR_SCALE, detect_table
from table_eval_core import (
    DEFAULT_COCO_PATH,
    MIN_DOT_POINTS,
    get_dot_centers_for_image,
    load_coco_annotations,
    score_detected_carpet,
    score_detected_quads,
)
from table_evaluation import save_debug_overlay


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
DEFAULT_IMAGES_DIR = "development_set" if Path("development_set").is_dir() else "new"
DEFAULT_STUDY_NAME = "table_overall_quality"
DEFAULT_STORAGE = "sqlite:///table_quality_optuna.db"
DEFAULT_BEST_PARAMS_OUT = "output/best_table_quality_params.json"
DEFAULT_TARGET_SCORE = "overall"
RATIO_PARAM_PAD = 120


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Use Optuna to maximize a table-evaluation metric "
            "(carpet, table, or overall) over a folder of images."
        )
    )
    parser.add_argument("--images-dir", default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--coco-json", default=DEFAULT_COCO_PATH)
    parser.add_argument("--study-name", default=DEFAULT_STUDY_NAME)
    parser.add_argument("--storage", default=DEFAULT_STORAGE)
    parser.add_argument("--n-trials", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=None, help="Timeout in seconds.")
    parser.add_argument("--limit", type=int, default=None, help="Only use the first N eligible images.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--cache-images",
        action="store_true",
        help="Preload images into RAM once to reduce disk I/O during optimization.",
    )
    parser.add_argument(
        "--best-params-out",
        default=DEFAULT_BEST_PARAMS_OUT,
        help="JSON path where the best trial summary will be saved.",
    )
    parser.add_argument(
        "--best-debug-dir",
        default=None,
        help="Optional directory where debug overlays for the best params will be saved.",
    )
    parser.add_argument(
        "--pruner-startup-trials",
        type=int,
        default=10,
        help="How many full trials to run before pruning becomes active.",
    )
    parser.add_argument(
        "--pruner-warmup-images",
        type=int,
        default=10,
        help="How many images each trial should process before pruning can trigger.",
    )
    parser.add_argument(
        "--target-score",
        choices=("carpet", "table", "overall"),
        default=DEFAULT_TARGET_SCORE,
        help="Which mean metric Optuna should maximize.",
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
            skipped.append(
                {
                    "image": image_path.name,
                    "reason": "missing_or_insufficient_dot_annotations",
                }
            )
            continue

        image = None
        if cache_images:
            image = cv2.imread(str(image_path))
            if image is None:
                skipped.append({"image": image_path.name, "reason": "failed_to_load"})
                continue

        records.append(
            {
                "path": str(image_path),
                "name": image_path.name,
                "image": image,
            }
        )

        if limit is not None and len(records) >= limit:
            break

    return records, skipped


def suggest_params(trial):
    params = DEFAULTS.copy()

    params["border_expand"] = trial.suggest_int("border_expand", 5, 150)
    params["max_scan_scale"] = trial.suggest_int("max_scan_scale", 40, 300)
    params["min_scan_scale"] = trial.suggest_int(
        "min_scan_scale",
        5,
        min(100, params["max_scan_scale"] - 5),
    )
    params["n_samples"] = trial.suggest_int("n_samples", 100, 1000, step=20)
    params["inlier_thresh"] = trial.suggest_int("inlier_thresh", 1, 12)

    for key in sorted(DEFAULTS):
        if not key.startswith(("front_", "side_")):
            continue
        default_value = DEFAULTS[key]
        low = max(5, default_value - RATIO_PARAM_PAD)
        high = min(400, default_value + RATIO_PARAM_PAD)
        params[key] = trial.suggest_int(key, low, high)

    return params


def trial_seed(base_seed, trial_number, image_index):
    return int(base_seed + trial_number * 100003 + image_index)


def metric_key_for_target(target_score):
    return {
        "carpet": "mean_carpet",
        "table": "mean_table",
        "overall": "mean_overall",
    }[target_score]


def format_metric(value):
    if value is None:
        return "not_computed"
    return f"{value:.4f}"


def evaluate_params(
    params,
    dataset,
    images_by_key,
    annotations_by_image,
    base_seed,
    target_score,
    trial=None,
):
    total_images = len(dataset)
    total_carpet = 0.0
    total_table = 0.0
    total_overall = 0.0
    failures = 0
    first_error = None
    target_metric_key = metric_key_for_target(target_score)

    for index, record in enumerate(dataset):
        image = record["image"].copy() if record["image"] is not None else cv2.imread(record["path"])
        if image is None:
            failures += 1
            if first_error is None:
                first_error = f"{record['name']}: failed to load image"
            continue

        np.random.seed(trial_seed(base_seed, 0 if trial is None else trial.number, index))

        try:
            pred_table, pred_carpet, *_ = detect_table(image.copy(), params)
            if pred_table is None or pred_carpet is None:
                raise ValueError("detect_table returned an empty quad")

            if target_score == "carpet":
                score_info = score_detected_carpet(
                    image_path=record["path"],
                    pred_carpet=pred_carpet,
                    images_by_key=images_by_key,
                    annotations_by_image=annotations_by_image,
                )
                total_carpet += float(score_info["carpet_score"])
            else:
                score_info = score_detected_quads(
                    image_path=record["path"],
                    pred_carpet=pred_carpet,
                    pred_table=pred_table,
                    images_by_key=images_by_key,
                    annotations_by_image=annotations_by_image,
                )
                total_carpet += float(score_info["carpet_score"])
                total_table += float(score_info["table_score"])
                total_overall += float(score_info["overall_score"])
        except Exception as exc:
            failures += 1
            if first_error is None:
                first_error = f"{record['name']}: {exc}"

        if trial is not None:
            processed = index + 1
            partial_metrics = {
                "mean_carpet": total_carpet / processed,
                "mean_table": total_table / processed,
                "mean_overall": total_overall / processed,
            }
            trial.report(partial_metrics[target_metric_key], step=processed)
            if trial.should_prune():
                if first_error is not None:
                    trial.set_user_attr("first_error", first_error)
                raise optuna.TrialPruned()

    denom = float(total_images) if total_images else 1.0
    mean_carpet = total_carpet / denom
    mean_table = total_table / denom if target_score != "carpet" else None
    mean_overall = total_overall / denom if target_score != "carpet" else None

    return {
        "mean_carpet": mean_carpet,
        "mean_table": mean_table,
        "mean_overall": mean_overall,
        "failures": failures,
        "successes": total_images - failures,
        "success_rate": (total_images - failures) / denom,
        "first_error": first_error,
    }


def humanize_params(params):
    human = {}
    for key, value in params.items():
        if key in ("min_scan_scale", "max_scan_scale"):
            human[key] = value / 100.0
        elif key.startswith(("front_", "side_")):
            human[key] = value / RATIO_TRACKBAR_SCALE
        else:
            human[key] = value
    return human


def print_params(params):
    human = humanize_params(params)
    for key in sorted(params):
        raw_value = params[key]
        human_value = human[key]
        if key in ("min_scan_scale", "max_scan_scale") or key.startswith(("front_", "side_")):
            print(f"  {key}: {human_value:.2f} (raw {raw_value})")
        else:
            print(f"  {key}: {human_value}")


def save_best_summary(output_path, args, dataset, skipped, best_params, best_trial):
    payload = {
        "study_name": args.study_name,
        "storage": args.storage,
        "images_dir": args.images_dir,
        "coco_json": args.coco_json,
        "target_score": args.target_score,
        "eligible_images": len(dataset),
        "skipped_images": skipped,
        "best_value": best_trial.value,
        "best_params_raw": best_params,
        "best_params_human": humanize_params(best_params),
        "best_trial_user_attrs": best_trial.user_attrs,
    }

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_best_debug_overlays(
    best_params,
    dataset,
    images_by_key,
    annotations_by_image,
    output_dir,
    base_seed,
    trial_number,
):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    saved = 0
    failed = 0

    for index, record in enumerate(dataset):
        image = record["image"].copy() if record["image"] is not None else cv2.imread(record["path"])
        if image is None:
            failed += 1
            continue

        np.random.seed(trial_seed(base_seed, trial_number, index))

        try:
            pred_table, pred_carpet, *_ = detect_table(image.copy(), best_params)
            if pred_table is None or pred_carpet is None:
                failed += 1
                continue

            score_info = score_detected_quads(
                image_path=record["path"],
                pred_carpet=pred_carpet,
                pred_table=pred_table,
                images_by_key=images_by_key,
                annotations_by_image=annotations_by_image,
            )
            debug_name = Path(record["name"]).stem + "_table_eval.png"
            save_debug_overlay(str(output_path / debug_name), image, score_info)
            saved += 1
        except Exception:
            failed += 1

    return saved, failed


def main():
    args = parse_args()

    if optuna is None:
        raise SystemExit(
            "Optuna is not installed in this environment. "
            "Install it with `venv\\Scripts\\pip install optuna`."
        )

    optuna.logging.set_verbosity(optuna.logging.INFO)
    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

    images_by_key, annotations_by_image, _ = load_coco_annotations(args.coco_json)
    dataset, skipped = load_dataset(
        images_dir=args.images_dir,
        images_by_key=images_by_key,
        annotations_by_image=annotations_by_image,
        limit=args.limit,
        cache_images=args.cache_images,
    )

    if not dataset:
        raise SystemExit("No eligible images found for optimization.")

    print(f"Loaded {len(dataset)} eligible images from {args.images_dir}")
    print(f"Optimizing target score: {args.target_score}")
    if skipped:
        print(f"Skipped {len(skipped)} images without usable dot annotations or image data")

    sampler = optuna.samplers.TPESampler(seed=args.seed, multivariate=True)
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
        params = suggest_params(trial)
        metrics = evaluate_params(
            params=params,
            dataset=dataset,
            images_by_key=images_by_key,
            annotations_by_image=annotations_by_image,
            base_seed=args.seed,
            target_score=args.target_score,
            trial=trial,
        )

        trial.set_user_attr("mean_carpet", metrics["mean_carpet"])
        trial.set_user_attr("mean_table", metrics["mean_table"])
        trial.set_user_attr("failures", metrics["failures"])
        trial.set_user_attr("success_rate", metrics["success_rate"])
        if metrics["first_error"] is not None:
            trial.set_user_attr("first_error", metrics["first_error"])

        return metrics[metric_key_for_target(args.target_score)]

    study.optimize(
        objective,
        n_trials=args.n_trials,
        timeout=args.timeout,
        n_jobs=1,
    )

    best_trial = study.best_trial
    best_params = DEFAULTS.copy()
    best_params.update(best_trial.params)

    print("\nBest trial")
    print(f"  optimized_{args.target_score}: {best_trial.value:.4f}")
    print(f"  mean_carpet:  {format_metric(best_trial.user_attrs.get('mean_carpet'))}")
    print(f"  mean_table:   {format_metric(best_trial.user_attrs.get('mean_table'))}")
    print(f"  mean_overall: {format_metric(best_trial.user_attrs.get('mean_overall'))}")
    print(f"  failures:     {best_trial.user_attrs.get('failures', 0)}")
    if "first_error" in best_trial.user_attrs:
        print(f"  first_error:  {best_trial.user_attrs['first_error']}")

    print("\nBest params")
    print_params(best_params)

    save_best_summary(args.best_params_out, args, dataset, skipped, best_params, best_trial)
    print(f"\nSaved best-trial summary to {args.best_params_out}")

    if args.best_debug_dir:
        saved, failed = save_best_debug_overlays(
            best_params=best_params,
            dataset=dataset,
            images_by_key=images_by_key,
            annotations_by_image=annotations_by_image,
            output_dir=args.best_debug_dir,
            base_seed=args.seed,
            trial_number=best_trial.number,
        )
        print(
            f"Saved {saved} best-trial debug overlays to {args.best_debug_dir} "
            f"(failed on {failed})"
        )


if __name__ == "__main__":
    main()
