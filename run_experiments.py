"""Run a grid of task2 training/eval experiments and store the results.

Sweeps over (dataset, architecture, augmentation level) combinations, training
each one with `architecture_report` (same code path as `task2.py eval`) and
collecting the resulting metrics into a single CSV/JSON for easy comparison.

Example:

    python3 run_experiments.py \\
        --datasets train,train_combined \\
        --architectures deep_cnn \\
        --augment-levels none,light,heavy \\
        --warped-augment-probabilities 0.0,0.35,0.5 \\
        --epochs 20
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import torch

from task2 import (
    DEFAULT_SEED,
    DEFAULT_TASK1_CACHE,
    DEFAULT_TASK1_DEBUG_DIR,
    MODEL_FACTORIES,
    architecture_report,
    read_coco_counts,
    set_seed,
)

# name -> (coco_json, images_dir)
DATASETS = {
    "development_set": ("new/_annotations.coco.json", "development_set"),
    "train": ("train/_annotations.coco.json", "train"),
    "train_combined": ("train_combined/_annotations.coco.json", "train_combined"),
}


def parse_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def build_args(
    *,
    val_ratio: float,
    seed: int,
    image_size: int,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    augment_level: str,
    warped_augment_probability: float,
    use_task1_counts: bool,
    task1_cache: str,
    task1_debug_dir: str,
    refresh_task1_cache: bool,
    cpu: bool,
) -> argparse.Namespace:
    return argparse.Namespace(
        val_ratio=val_ratio,
        seed=seed,
        image_size=image_size,
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
        augment_level=augment_level,
        warped_augment_probability=warped_augment_probability,
        use_task1_counts=use_task1_counts,
        task1_cache=task1_cache,
        task1_debug_dir=task1_debug_dir,
        refresh_task1_cache=refresh_task1_cache,
        cpu=cpu,
    )


def flatten_metrics(metrics: dict) -> dict:
    """Flatten nested by_source/* dicts into flat columns, rounding floats."""
    flat = {}
    for key, value in metrics.items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                flat[f"{key}/{sub_key}"] = round(sub_value, 4) if isinstance(sub_value, float) else sub_value
        else:
            flat[key] = round(value, 4) if isinstance(value, float) else value
    return flat


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep task2 training over datasets/architectures/augmentation.")
    parser.add_argument("--datasets", type=parse_list, default=["train"], help=f"Comma-separated dataset names: {', '.join(DATASETS)}")
    parser.add_argument("--architectures", type=parse_list, default=["deep_cnn"], help=f"Comma-separated architectures: {', '.join(MODEL_FACTORIES)} (or 'all')")
    parser.add_argument("--augment-levels", type=parse_list, default=["none", "light", "heavy"], help="Comma-separated augmentation levels: none, light, heavy")
    parser.add_argument("--warped-augment-probabilities", type=parse_float_list, default=[0.0, 0.35, 0.5], help="Comma-separated probabilities for train-only warped-table augmentation, e.g. 0.0,0.35,0.5")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--refresh-task1-cache", action="store_true")
    parser.add_argument("--output-dir", default="output/task2/experiments")
    args = parser.parse_args()

    architectures = list(MODEL_FACTORIES) if args.architectures == ["all"] else args.architectures
    for arch in architectures:
        if arch not in MODEL_FACTORIES:
            raise ValueError(f"Unknown architecture: {arch} (choices: {sorted(MODEL_FACTORIES)})")
    for dataset in args.datasets:
        if dataset not in DATASETS:
            raise ValueError(f"Unknown dataset: {dataset} (choices: {sorted(DATASETS)})")
    for level in args.augment_levels:
        if level not in ("none", "light", "heavy"):
            raise ValueError(f"Unknown augment level: {level} (choices: none, light, heavy)")
    for probability in args.warped_augment_probabilities:
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"Invalid warped augment probability: {probability} (must be between 0 and 1)")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"device={device}")

    rows: list[dict] = []
    for dataset in args.datasets:
        coco_json, images_dir = DATASETS[dataset]
        print(f"\n=== Loading dataset '{dataset}' ({images_dir}) ===")
        samples = read_coco_counts(
            Path(coco_json),
            Path(images_dir),
            include_task1_counts=True,
            task1_cache_path=DEFAULT_TASK1_CACHE,
            task1_debug_dir=DEFAULT_TASK1_DEBUG_DIR,
            refresh_task1_cache=args.refresh_task1_cache,
        )

        for augment_level in args.augment_levels:
            for warped_augment_probability in args.warped_augment_probabilities:
                for architecture in architectures:
                    print(
                        f"\n--- dataset={dataset} architecture={architecture} "
                        f"augment={augment_level} warped_prob={warped_augment_probability:.2f} ---"
                    )
                    set_seed(args.seed)
                    run_args = build_args(
                        val_ratio=args.val_ratio,
                        seed=args.seed,
                        image_size=args.image_size,
                        batch_size=args.batch_size,
                        epochs=args.epochs,
                        learning_rate=args.learning_rate,
                        augment_level=augment_level,
                        warped_augment_probability=warped_augment_probability,
                        use_task1_counts=True,
                        task1_cache=str(DEFAULT_TASK1_CACHE),
                        task1_debug_dir=str(DEFAULT_TASK1_DEBUG_DIR),
                        refresh_task1_cache=False,
                        cpu=args.cpu,
                    )
                    results = architecture_report([architecture], samples, run_args, device)
                    metrics = flatten_metrics(results[0])
                    row = {
                        "dataset": dataset,
                        "architecture": architecture,
                        "augment_level": augment_level,
                        "warped_augment_probability": round(warped_augment_probability, 4),
                        **{k: v for k, v in metrics.items() if k != "architecture"},
                    }
                    rows.append(row)
                    print(json.dumps(row, indent=2))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = output_dir / f"experiments_{timestamp}.json"
    csv_path = output_dir / f"experiments_{timestamp}.csv"

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)

    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} results to:\n  {json_path}\n  {csv_path}")

    # Print a compact summary table sorted by mae.
    print("\n=== Summary (sorted by mae) ===")
    header = ["dataset", "architecture", "augment_level", "warped_augment_probability", "mae", "rmse", "exact_accuracy", "within_1_accuracy"]
    print(" | ".join(f"{h:>16}" for h in header))
    for row in sorted(rows, key=lambda r: r.get("mae", float("inf"))):
        print(" | ".join(f"{str(row.get(h, '')):>16}" for h in header))


if __name__ == "__main__":
    main()
