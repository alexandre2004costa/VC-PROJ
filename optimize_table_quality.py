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
from split_images_by_view import classify_image_path


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
DEFAULT_IMAGES_DIR = "original" if Path("original").is_dir() else "new"
DEFAULT_STUDY_NAME = "table_front_quality"
DEFAULT_STORAGE = "sqlite:///table_quality_optuna.db"
DEFAULT_BEST_PARAMS_OUT = "output/best_front_table_quality_params.json"
DEFAULT_CARPET_PARAMS_CANDIDATES = (
    "output/best_carpet_detection_params_99.json",
    "output/best_carpet_detection_params.json",
)
DEFAULT_TARGET_SCORE = "table"
DEFAULT_VIEW_FILTER = "front"
DEFAULT_SCORE_CAP = 0.97
DEFAULT_LOW_SCORE_GAMMA = 3.0
DEFAULT_MIN_TABLE_SCORE = 0.30
RATIO_PARAM_PAD = 120
CARPET_INT_PAD = {
    "felt_lower_h": 8,
    "felt_lower_s": 20,
    "felt_lower_v": 20,
    "felt_upper_h": 4,
    "felt_upper_s": 12,
    "felt_upper_v": 12,
    "felt_close_kernel": 4,
    "felt_open_kernel": 4,
}
CARPET_FLOAT_PAD = {
    "contour_area_min_pct": 1.5,
    "contour_area_max_pct": 4.0,
    "contour_solidity_min": 6.0,
    "contour_center_margin_pct": 6.0,
    "contour_poly_epsilon_pct": 0.8,
}
FLOAT_STEP = 0.01
MIN_SCAN_SCALE_BOUNDS = (5, 100)
MAX_SCAN_SCALE_BOUNDS = (40, 300)
CARPET_PARAM_KEYS = (
    "felt_lower_h",
    "felt_lower_s",
    "felt_lower_v",
    "felt_upper_h",
    "felt_upper_s",
    "felt_upper_v",
    "felt_close_kernel",
    "felt_open_kernel",
    "contour_area_min_pct",
    "contour_area_max_pct",
    "contour_solidity_min",
    "contour_center_margin_pct",
    "contour_poly_epsilon_pct",
)
FRONT_TUNABLE_PARAM_KEYS = (
    "front_bottom_end",
    "front_bottom_start",
    "front_depth_gain",
    "front_lateral_gain",
    "front_left_end",
    "front_left_start",
    "front_right_end",
    "front_right_start",
    "front_skew_gain",
    "front_top_end",
    "front_top_start",
    "front_vertical_gain",
)


def default_frozen_carpet_params_path():
    for candidate in DEFAULT_CARPET_PARAMS_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    return None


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
    parser.add_argument("--n-trials", type=int, default=500)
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
    parser.add_argument(
        "--score-cap",
        type=float,
        default=DEFAULT_SCORE_CAP,
        help="Per-image target scores above this cap stop contributing additional reward.",
    )
    parser.add_argument(
        "--low-score-gamma",
        type=float,
        default=DEFAULT_LOW_SCORE_GAMMA,
        help="Exponent applied below the cap; values >1 penalize low scores more strongly.",
    )
    parser.add_argument(
        "--min-table-score",
        type=float,
        default=DEFAULT_MIN_TABLE_SCORE,
        help="Hard-prune threshold for per-image table score when optimizing table quality.",
    )
    parser.add_argument(
        "--freeze-carpet-params",
        default=None,
        help=(
            "Optional JSON file with already-found carpet params. If omitted, non-tuned params "
            "stay exactly as table_detect.DEFAULTS."
        ),
    )
    parser.add_argument(
        "--view-filter",
        choices=("front", "side", "top_down", "unknown"),
        default=DEFAULT_VIEW_FILTER,
        help="Only optimize on images classified as this view.",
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


def load_dataset(images_dir, images_by_key, annotations_by_image, limit=None, cache_images=False, view_filter=None):
    records = []
    skipped = []

    for image_path in collect_image_paths(images_dir):
        try:
            image_view = classify_image_path(str(image_path))
        except Exception:
            image_view = "unknown"
        if view_filter is not None and image_view != view_filter:
            skipped.append(
                {
                    "image": image_path.name,
                    "reason": f"view_mismatch:{image_view}",
                }
            )
            continue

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
                "view": image_view,
                "image": image,
            }
        )

        if limit is not None and len(records) >= limit:
            break

    return records, skipped


def stepped_float_bounds(center, pad, lower_limit=0.01, upper_limit=99.99, step=FLOAT_STEP):
    scale = int(round(1.0 / step))
    low = max(lower_limit, float(center) - float(pad))
    high = min(upper_limit, float(center) + float(pad))
    low_i = int(np.ceil(low * scale - 1e-9))
    high_i = int(np.floor(high * scale + 1e-9))
    if high_i <= low_i:
        high_i = low_i + 1
    return low_i / scale, high_i / scale


def load_frozen_carpet_params(json_path):
    if not json_path:
        return {}

    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    source = payload.get("best_params_raw")
    if source is None:
        source = payload.get("best_params")
    if source is None:
        raise ValueError(f"No best params found in carpet params file: {json_path}")

    frozen = {}
    for key in CARPET_PARAM_KEYS:
        if key in source:
            frozen[key] = source[key]
    missing = [key for key in CARPET_PARAM_KEYS if key not in frozen]
    if missing:
        raise ValueError(
            f"Missing carpet params in {json_path}: {', '.join(missing)}"
        )
    return frozen


def suggest_params(trial, frozen_carpet_params=None, tunable_param_keys=FRONT_TUNABLE_PARAM_KEYS):
    params = DEFAULTS.copy()
    if frozen_carpet_params:
        params.update(frozen_carpet_params)
    tuned_keys = set(tunable_param_keys)

    if not frozen_carpet_params and any(key in tuned_keys for key in CARPET_PARAM_KEYS):
        params["felt_lower_h"] = trial.suggest_int(
            "felt_lower_h",
            max(0, DEFAULTS["felt_lower_h"] - CARPET_INT_PAD["felt_lower_h"]),
            min(179, DEFAULTS["felt_lower_h"] + CARPET_INT_PAD["felt_lower_h"]),
        )
        params["felt_lower_s"] = trial.suggest_int(
            "felt_lower_s",
            max(0, DEFAULTS["felt_lower_s"] - CARPET_INT_PAD["felt_lower_s"]),
            min(255, DEFAULTS["felt_lower_s"] + CARPET_INT_PAD["felt_lower_s"]),
        )
        params["felt_lower_v"] = trial.suggest_int(
            "felt_lower_v",
            max(0, DEFAULTS["felt_lower_v"] - CARPET_INT_PAD["felt_lower_v"]),
            min(255, DEFAULTS["felt_lower_v"] + CARPET_INT_PAD["felt_lower_v"]),
        )
        params["felt_upper_h"] = trial.suggest_int(
            "felt_upper_h",
            max(0, DEFAULTS["felt_upper_h"] - CARPET_INT_PAD["felt_upper_h"]),
            min(179, DEFAULTS["felt_upper_h"] + CARPET_INT_PAD["felt_upper_h"]),
        )
        params["felt_upper_s"] = trial.suggest_int(
            "felt_upper_s",
            max(0, DEFAULTS["felt_upper_s"] - CARPET_INT_PAD["felt_upper_s"]),
            min(255, DEFAULTS["felt_upper_s"] + CARPET_INT_PAD["felt_upper_s"]),
        )
        params["felt_upper_v"] = trial.suggest_int(
            "felt_upper_v",
            max(0, DEFAULTS["felt_upper_v"] - CARPET_INT_PAD["felt_upper_v"]),
            min(255, DEFAULTS["felt_upper_v"] + CARPET_INT_PAD["felt_upper_v"]),
        )
        params["felt_close_kernel"] = trial.suggest_int(
            "felt_close_kernel",
            max(3, DEFAULTS["felt_close_kernel"] - CARPET_INT_PAD["felt_close_kernel"]),
            min(31, DEFAULTS["felt_close_kernel"] + CARPET_INT_PAD["felt_close_kernel"]),
            step=2,
        )
        params["felt_open_kernel"] = trial.suggest_int(
            "felt_open_kernel",
            max(3, DEFAULTS["felt_open_kernel"] - CARPET_INT_PAD["felt_open_kernel"]),
            min(15, DEFAULTS["felt_open_kernel"] + CARPET_INT_PAD["felt_open_kernel"]),
            step=2,
        )
        area_min_low, area_min_high = stepped_float_bounds(
            DEFAULTS["contour_area_min_pct"],
            CARPET_FLOAT_PAD["contour_area_min_pct"],
        )
        params["contour_area_min_pct"] = trial.suggest_float(
            "contour_area_min_pct",
            area_min_low,
            area_min_high,
            step=FLOAT_STEP,
        )
        area_max_low, area_max_high = stepped_float_bounds(
            DEFAULTS["contour_area_max_pct"],
            CARPET_FLOAT_PAD["contour_area_max_pct"],
        )
        params["contour_area_max_pct"] = trial.suggest_float(
            "contour_area_max_pct",
            area_max_low,
            area_max_high,
            step=FLOAT_STEP,
        )
        solidity_low, solidity_high = stepped_float_bounds(
            DEFAULTS["contour_solidity_min"],
            CARPET_FLOAT_PAD["contour_solidity_min"],
        )
        params["contour_solidity_min"] = trial.suggest_float(
            "contour_solidity_min",
            solidity_low,
            solidity_high,
            step=FLOAT_STEP,
        )
        center_margin_low, center_margin_high = stepped_float_bounds(
            DEFAULTS["contour_center_margin_pct"],
            CARPET_FLOAT_PAD["contour_center_margin_pct"],
        )
        params["contour_center_margin_pct"] = trial.suggest_float(
            "contour_center_margin_pct",
            center_margin_low,
            center_margin_high,
            step=FLOAT_STEP,
        )
        epsilon_low, epsilon_high = stepped_float_bounds(
            DEFAULTS["contour_poly_epsilon_pct"],
            CARPET_FLOAT_PAD["contour_poly_epsilon_pct"],
        )
        params["contour_poly_epsilon_pct"] = trial.suggest_float(
            "contour_poly_epsilon_pct",
            epsilon_low,
            epsilon_high,
            step=FLOAT_STEP,
        )

    if "border_expand" in tuned_keys:
        params["border_expand"] = trial.suggest_int("border_expand", 5, 150)
    if "max_scan_scale" in tuned_keys:
        params["max_scan_scale"] = trial.suggest_float(
            "max_scan_scale",
            MAX_SCAN_SCALE_BOUNDS[0] / 100.0,
            MAX_SCAN_SCALE_BOUNDS[1] / 100.0,
            step=FLOAT_STEP,
        ) * 100.0
    if "min_scan_scale" in tuned_keys:
        params["min_scan_scale"] = trial.suggest_float(
            "min_scan_scale",
            MIN_SCAN_SCALE_BOUNDS[0] / 100.0,
            MIN_SCAN_SCALE_BOUNDS[1] / 100.0,
            step=FLOAT_STEP,
        ) * 100.0
    params["n_samples"] = DEFAULTS["n_samples"]
    if "inlier_thresh" in tuned_keys:
        params["inlier_thresh"] = trial.suggest_float("inlier_thresh", 1.0, 12.0, step=FLOAT_STEP)

    for key in sorted(DEFAULTS):
        if key not in tuned_keys:
            continue
        default_value = DEFAULTS[key]
        if key.endswith("_gain"):
            params[key] = trial.suggest_float(
                key,
                -RATIO_PARAM_PAD / RATIO_TRACKBAR_SCALE,
                RATIO_PARAM_PAD / RATIO_TRACKBAR_SCALE,
                step=FLOAT_STEP,
            ) * RATIO_TRACKBAR_SCALE
        else:
            low = max(5, default_value - RATIO_PARAM_PAD) / RATIO_TRACKBAR_SCALE
            high = min(400, default_value + RATIO_PARAM_PAD) / RATIO_TRACKBAR_SCALE
            params[key] = trial.suggest_float(key, low, high, step=FLOAT_STEP) * RATIO_TRACKBAR_SCALE

    if params["felt_upper_h"] <= params["felt_lower_h"]:
        params["felt_upper_h"] = min(179, params["felt_lower_h"] + 1)
    if params["felt_upper_s"] <= params["felt_lower_s"]:
        params["felt_upper_s"] = min(255, params["felt_lower_s"] + 1)
    if params["felt_upper_v"] <= params["felt_lower_v"]:
        params["felt_upper_v"] = min(255, params["felt_lower_v"] + 1)
    if params["contour_area_max_pct"] <= params["contour_area_min_pct"]:
        params["contour_area_max_pct"] = min(99.99, params["contour_area_min_pct"] + 0.01)
    if params["min_scan_scale"] >= params["max_scan_scale"]:
        mid = 0.5 * (params["min_scan_scale"] + params["max_scan_scale"])
        params["min_scan_scale"] = max(MIN_SCAN_SCALE_BOUNDS[0], mid - 2.5)
        params["max_scan_scale"] = min(MAX_SCAN_SCALE_BOUNDS[1], mid + 2.5)

    return params


def trial_seed(base_seed, trial_number, image_index):
    return int(base_seed + trial_number * 100003 + image_index)


def default_trial_params(tunable_param_keys=FRONT_TUNABLE_PARAM_KEYS):
    params = {}

    for key in tunable_param_keys:
        value = DEFAULTS[key]
        if key in ("min_scan_scale", "max_scan_scale"):
            params[key] = value / 100.0
        elif key.startswith(("front_", "side_")):
            params[key] = value / RATIO_TRACKBAR_SCALE
        else:
            params[key] = value

    return params


def metric_key_for_target(target_score):
    return {
        "carpet": "mean_carpet",
        "table": "mean_table",
        "overall": "mean_overall",
    }[target_score]


def adjusted_objective_score(score, score_cap, low_score_gamma):
    capped = min(float(score), float(score_cap))
    if score_cap <= 0.0:
        return capped
    normalized = max(0.0, min(1.0, capped / score_cap))
    return float(score_cap * (normalized ** low_score_gamma))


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
    score_cap,
    low_score_gamma,
    min_table_score,
    trial=None,
):
    total_images = len(dataset)
    total_carpet = 0.0
    total_table = 0.0
    total_overall = 0.0
    total_adjusted_target = 0.0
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
                if trial is not None:
                    reason = f"{record['name']}: detect_table returned an empty quad"
                    trial.set_user_attr("first_error", reason)
                    raise optuna.TrialPruned()
                raise ValueError("detect_table returned an empty quad")

            if target_score == "carpet":
                score_info = score_detected_carpet(
                    image_path=record["path"],
                    pred_carpet=pred_carpet,
                    images_by_key=images_by_key,
                    annotations_by_image=annotations_by_image,
                )
                carpet_score = float(score_info["carpet_score"])
                total_carpet += carpet_score
                total_adjusted_target += adjusted_objective_score(
                    carpet_score,
                    score_cap=score_cap,
                    low_score_gamma=low_score_gamma,
                )
            else:
                score_info = score_detected_quads(
                    image_path=record["path"],
                    pred_carpet=pred_carpet,
                    pred_table=pred_table,
                    images_by_key=images_by_key,
                    annotations_by_image=annotations_by_image,
                )
                carpet_score = float(score_info["carpet_score"])
                table_score = float(score_info["table_score"])
                overall_score = float(score_info["overall_score"])
                total_carpet += carpet_score
                total_table += table_score
                total_overall += overall_score
                target_score_value = table_score if target_score == "table" else overall_score
                total_adjusted_target += adjusted_objective_score(
                    target_score_value,
                    score_cap=score_cap,
                    low_score_gamma=low_score_gamma,
                )
                if (
                    trial is not None
                    and target_score == "table"
                    and min_table_score is not None
                    and min_table_score >= 0.0
                    and table_score < min_table_score
                ):
                    trial.set_user_attr("pruned_image", record["name"])
                    trial.set_user_attr("pruned_table_score", table_score)
                    raise optuna.TrialPruned(
                        f"{record['name']} table_score={table_score:.4f} < {min_table_score:.4f}"
                    )
        except optuna.TrialPruned:
            raise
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
                "adjusted_target": total_adjusted_target / processed,
            }
            report_metric = partial_metrics["adjusted_target"] if target_score in ("table", "overall", "carpet") else partial_metrics[target_metric_key]
            trial.report(report_metric, step=processed)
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
        "adjusted_target": total_adjusted_target / denom,
        "failures": failures,
        "successes": total_images - failures,
        "success_rate": (total_images - failures) / denom,
        "first_error": first_error,
    }


def humanize_params(params):
    human = {}
    for key, value in params.items():
        if key in ("min_scan_scale", "max_scan_scale"):
            human[key] = float(value) / 100.0
        elif key.startswith(("front_", "side_")):
            human[key] = float(value) / RATIO_TRACKBAR_SCALE
        else:
            human[key] = value
    return human


def resolve_runtime_params(trial_params, frozen_carpet_params=None):
    params = DEFAULTS.copy()
    if frozen_carpet_params:
        params.update(frozen_carpet_params)

    for key, value in trial_params.items():
        if key in ("min_scan_scale", "max_scan_scale"):
            params[key] = float(value) * 100.0
        elif key.startswith(("front_", "side_")):
            params[key] = float(value) * RATIO_TRACKBAR_SCALE
        else:
            params[key] = value

    return params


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
        "view_filter": args.view_filter,
        "tunable_param_keys": list(FRONT_TUNABLE_PARAM_KEYS),
        "target_score": args.target_score,
        "score_cap": args.score_cap,
        "low_score_gamma": args.low_score_gamma,
        "min_table_score": args.min_table_score,
        "eligible_images": len(dataset),
        "skipped_images": skipped,
        "best_value": best_trial.value,
        "best_trial_params_optuna": best_trial.params,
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

    frozen_carpet_params = load_frozen_carpet_params(args.freeze_carpet_params)
    if frozen_carpet_params:
        print(f"Freezing carpet params from {args.freeze_carpet_params}")
    else:
        print("No frozen carpet params provided; non-tuned params stay at table_detect.DEFAULTS.")

    images_by_key, annotations_by_image, _ = load_coco_annotations(args.coco_json)
    dataset, skipped = load_dataset(
        images_dir=args.images_dir,
        images_by_key=images_by_key,
        annotations_by_image=annotations_by_image,
        limit=args.limit,
        cache_images=args.cache_images,
        view_filter=args.view_filter,
    )

    if not dataset:
        raise SystemExit("No eligible images found for optimization.")

    print(f"Loaded {len(dataset)} eligible {args.view_filter} images from {args.images_dir}")
    print(f"Optimizing target score: {args.target_score}")
    print(f"Tunable params: {', '.join(FRONT_TUNABLE_PARAM_KEYS)}")
    print(
        f"Objective shaping: cap={args.score_cap:.3f}  "
        f"gamma={args.low_score_gamma:.2f}  "
        f"min_table_score={args.min_table_score:.3f}"
    )
    if skipped:
        print(f"Skipped {len(skipped)} images without usable dot annotations or image data")

    sampler = optuna.samplers.TPESampler(
        seed=args.seed,
        multivariate=False,
        warn_independent_sampling=False,
    )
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
    baseline_trial_params = default_trial_params(FRONT_TUNABLE_PARAM_KEYS)
    study.enqueue_trial(
        baseline_trial_params,
        user_attrs={
            "seeded_from": "table_detect.DEFAULTS",
            "frozen_carpet_params": bool(frozen_carpet_params),
            "view_filter": args.view_filter,
        },
        skip_if_exists=True,
    )
    print("Enqueued baseline trial from table_detect.DEFAULTS (skip_if_exists=True)")

    def objective(trial):
        params = suggest_params(
            trial,
            frozen_carpet_params=frozen_carpet_params,
            tunable_param_keys=FRONT_TUNABLE_PARAM_KEYS,
        )
        metrics = evaluate_params(
            params=params,
            dataset=dataset,
            images_by_key=images_by_key,
            annotations_by_image=annotations_by_image,
            base_seed=args.seed,
            target_score=args.target_score,
            score_cap=args.score_cap,
            low_score_gamma=args.low_score_gamma,
            min_table_score=args.min_table_score,
            trial=trial,
        )

        trial.set_user_attr("mean_carpet", metrics["mean_carpet"])
        trial.set_user_attr("mean_table", metrics["mean_table"])
        trial.set_user_attr("mean_overall", metrics["mean_overall"])
        trial.set_user_attr("adjusted_target", metrics["adjusted_target"])
        trial.set_user_attr("failures", metrics["failures"])
        trial.set_user_attr("success_rate", metrics["success_rate"])
        if metrics["first_error"] is not None:
            trial.set_user_attr("first_error", metrics["first_error"])

        return metrics["adjusted_target"]

    study.optimize(
        objective,
        n_trials=args.n_trials,
        timeout=args.timeout,
        n_jobs=1,
    )

    best_trial = study.best_trial
    best_params = resolve_runtime_params(
        best_trial.params,
        frozen_carpet_params=frozen_carpet_params,
    )

    print("\nBest trial")
    print(f"  optimized_{args.target_score}: {best_trial.value:.4f}")
    print(f"  adjusted_target: {format_metric(best_trial.user_attrs.get('adjusted_target'))}")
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
