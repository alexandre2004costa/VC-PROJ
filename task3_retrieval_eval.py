from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

from task3_retrieval import render_topk_strip
from task3_utils import (
    BALL_FAMILY_CLASSES,
    build_layout_index_from_annotations,
    build_layout_index_from_multiclass_predictions,
    build_layout_index_from_task1_cache,
    build_retrieval_index,
    cache_top_views,
    canonical_table_id,
    collect_task1_layout_predictions,
    evaluate_retrieval_against_reference,
    filter_gallery_excluding_table_groups,
    load_coco_records_multiclass,
    run_yolo_multiclass_predictions,
    retrieve_topk_from_index,
)


ROOT = Path(__file__).resolve().parent
SOURCE_DIR = ROOT / "train"
SOURCE_COCO = SOURCE_DIR / "_annotations.coco.json"
OUTPUT_DIR = ROOT / "eval_output" / "task3_retrieval_quantitative"
TOP_VIEW_DIR = ROOT / "output" / "task3_retrieval_quantitative"
TASK1_CACHE_JSON = TOP_VIEW_DIR / "task1_layout_cache.json"
TASK1_DEBUG_DIR = TOP_VIEW_DIR / "task1_layout_debug"
MULTICLASS_WEIGHTS = ROOT / "output" / "task3_runs" / "yolov8s" / "weights" / "best.pt"
MULTICLASS_CONF = 0.4
SEED = 42
VAL_RATIO = 0.2


def split_records(records: list, seed: int = SEED, val_ratio: float = VAL_RATIO) -> tuple[list, list]:
    shuffled = records.copy()
    random.Random(seed).shuffle(shuffled)
    val_size = max(1, round(len(shuffled) * val_ratio))
    val_records = shuffled[:val_size]
    train_records = shuffled[val_size:]
    return train_records, val_records


def save_sample_strips(
    method_name: str,
    query_top_views: dict[str, Path],
    gallery_top_views: dict[str, Path],
    query_index: dict[str, object],
    gallery_index: dict[str, object],
    sample_queries: list[str],
) -> None:
    out_dir = OUTPUT_DIR / method_name
    out_dir.mkdir(parents=True, exist_ok=True)
    for query_name in sample_queries:
        topk = retrieve_topk_from_index(query_name, query_index, gallery_index, k=5)
        render_topk_strip(
            query_name=query_name,
            query_path=query_top_views[query_name],
            matches=topk,
            gallery_cache=gallery_top_views,
            output_path=out_dir / f"top5_{Path(query_name).stem}.jpg",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Task 3.2 retrieval against a layout-based reference.")
    parser.add_argument("--with-task1-layout", action="store_true", help="Also evaluate a layout descriptor built from Task 1 detections.")
    parser.add_argument(
        "--skip-task3-layout",
        action="store_true",
        help="Skip the layout descriptor built from the final Task 3.1 multiclass detector.",
    )
    parser.add_argument(
        "--multiclass-weights",
        default=str(MULTICLASS_WEIGHTS),
        help="Path to the trained Task 3.1 multiclass YOLO weights.",
    )
    parser.add_argument(
        "--multiclass-conf",
        type=float,
        default=MULTICLASS_CONF,
        help="Confidence threshold for the Task 3.1 multiclass detector.",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TOP_VIEW_DIR.mkdir(parents=True, exist_ok=True)

    records, boxes_by_image_id = load_coco_records_multiclass(SOURCE_COCO, SOURCE_DIR, BALL_FAMILY_CLASSES)
    train_records, val_records = split_records(records)

    train_dir = TOP_VIEW_DIR / "images_train"
    val_dir = TOP_VIEW_DIR / "images_val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    for record in train_records:
        target = train_dir / record.image_path.name
        if not target.exists():
            target.write_bytes(record.image_path.read_bytes())
    for record in val_records:
        target = val_dir / record.image_path.name
        if not target.exists():
            target.write_bytes(record.image_path.read_bytes())

    train_top_views = cache_top_views(train_dir, TOP_VIEW_DIR / "gallery_top_views")
    val_top_views = cache_top_views(val_dir, TOP_VIEW_DIR / "query_top_views")
    gallery_top_views = filter_gallery_excluding_table_groups(train_top_views, val_top_views)

    gallery_names = set(gallery_top_views)
    query_names = set(val_top_views)
    gallery_records = [record for record in train_records if record.image_path.name in gallery_names]
    query_records = [record for record in val_records if record.image_path.name in query_names]

    reference_gallery_index = build_layout_index_from_annotations(gallery_records, boxes_by_image_id)
    reference_query_index = build_layout_index_from_annotations(query_records, boxes_by_image_id)

    appearance_gallery_index = build_retrieval_index(gallery_top_views)
    appearance_query_index = build_retrieval_index(val_top_views)

    rows = [
        {
            "method": "appearance_topview",
            **evaluate_retrieval_against_reference(
                appearance_query_index,
                appearance_gallery_index,
                reference_query_index,
                reference_gallery_index,
                topk=5,
            ),
        }
    ]

    sample_queries = random.Random(SEED).sample(sorted(val_top_views), min(5, len(val_top_views)))
    save_sample_strips(
        "appearance_topview",
        val_top_views,
        gallery_top_views,
        appearance_query_index,
        appearance_gallery_index,
        sample_queries,
    )

    if args.with_task1_layout:
        image_paths_by_name = {**{name: path for name, path in gallery_top_views.items()}, **{name: path for name, path in val_top_views.items()}}
        task1_cache = collect_task1_layout_predictions(image_paths_by_name, TASK1_CACHE_JSON, TASK1_DEBUG_DIR)
        task1_gallery_cache = {name: task1_cache[name] for name in sorted(gallery_top_views) if name in task1_cache}
        task1_query_cache = {name: task1_cache[name] for name in sorted(val_top_views) if name in task1_cache}
        task1_gallery_index = build_layout_index_from_task1_cache(task1_gallery_cache)
        task1_query_index = build_layout_index_from_task1_cache(task1_query_cache)

        rows.append(
            {
                "method": "task1_layout_coords",
                **evaluate_retrieval_against_reference(
                    task1_query_index,
                    task1_gallery_index,
                    reference_query_index,
                    reference_gallery_index,
                    topk=5,
                ),
            }
        )
        save_sample_strips(
            "task1_layout_coords",
            val_top_views,
            gallery_top_views,
            task1_query_index,
            task1_gallery_index,
            sample_queries,
        )

    multiclass_weights = Path(args.multiclass_weights)
    if not args.skip_task3_layout and multiclass_weights.exists():
        multiclass_model = YOLO(str(multiclass_weights))
        multiclass_gallery_preds = run_yolo_multiclass_predictions(multiclass_model, train_dir, conf=args.multiclass_conf)
        multiclass_query_preds = run_yolo_multiclass_predictions(multiclass_model, val_dir, conf=args.multiclass_conf)
        multiclass_gallery_index = build_layout_index_from_multiclass_predictions(gallery_records, multiclass_gallery_preds)
        multiclass_query_index = build_layout_index_from_multiclass_predictions(query_records, multiclass_query_preds)

        rows.append(
            {
                "method": "task3_multiclass_layout_coords",
                **evaluate_retrieval_against_reference(
                    multiclass_query_index,
                    multiclass_gallery_index,
                    reference_query_index,
                    reference_gallery_index,
                    topk=5,
                ),
            }
        )
        save_sample_strips(
            "task3_multiclass_layout_coords",
            val_top_views,
            gallery_top_views,
            multiclass_query_index,
            multiclass_gallery_index,
            sample_queries,
        )

    report = {
        "seed": SEED,
        "val_ratio": VAL_RATIO,
        "gallery_size": len(gallery_top_views),
        "query_size": len(val_top_views),
        "same_table_group_filter": True,
        "reference": "ground-truth ball layout descriptor in top-view coordinates",
        "task3_multiclass_weights": str(multiclass_weights) if multiclass_weights.exists() else None,
        "task3_multiclass_conf": args.multiclass_conf,
        "methods": rows,
        "sample_queries": [
            {"image": name, "group": canonical_table_id(name)}
            for name in sample_queries
        ],
    }

    report_path = OUTPUT_DIR / "retrieval_metrics.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    df = pd.DataFrame(rows).set_index("method")
    print(f"gallery size: {len(gallery_top_views)}")
    print(f"query size:   {len(val_top_views)}")
    print("\nMetrics:")
    print(df.round(4).to_string())
    print(f"\nJSON report: {report_path}")
    print(f"Sample strips: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
