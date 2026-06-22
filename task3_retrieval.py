from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

from task3_utils import (
    cache_top_views,
    canonical_table_id,
    filter_gallery_excluding_table_groups,
    retrieve_topk_tables,
)


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "eval_output" / "task3_retrieval_baseline"
TOP_VIEW_DIR = ROOT / "output" / "task3_retrieval"


def resolve_existing_dir(candidates: list[Path]) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    joined = "\n".join(f"- {path}" for path in candidates)
    raise FileNotFoundError(f"None of the candidate directories exist:\n{joined}")


TRAIN_DIR = resolve_existing_dir(
    [
        ROOT / "train",
        ROOT / "datasets" / "yolo_unified" / "train" / "images",
    ]
)
VAL_DIR = resolve_existing_dir(
    [
        ROOT / "development_set",
        ROOT / "datasets" / "yolo_unified" / "valid" / "images",
        ROOT / "datasets" / "yolo_unified" / "test" / "images",
    ]
)


def build_index_from_cache(cache_map: dict[str, Path]) -> dict[str, np.ndarray]:
    from task3_utils import build_retrieval_index

    return build_retrieval_index(cache_map)


def resize_to_height(image: np.ndarray, height: int) -> np.ndarray:
    width = max(1, int(image.shape[1] * (height / image.shape[0])))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def render_topk_strip(
    query_name: str,
    query_path: Path,
    matches: list[tuple[str, float]],
    gallery_cache: dict[str, Path],
    output_path: Path,
) -> None:
    panels: list[np.ndarray] = []

    query_img = cv2.imread(str(query_path))
    if query_img is None:
        raise ValueError(f"Failed to read query top view: {query_path}")
    query_panel = resize_to_height(query_img, 260)
    cv2.rectangle(query_panel, (0, 0), (query_panel.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(query_panel, f"QUERY {query_name}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    panels.append(query_panel)

    for rank, (match_name, distance) in enumerate(matches, start=1):
        match_img = cv2.imread(str(gallery_cache[match_name]))
        if match_img is None:
            raise ValueError(f"Failed to read match top view: {gallery_cache[match_name]}")
        match_panel = resize_to_height(match_img, 260)
        cv2.rectangle(match_panel, (0, 0), (match_panel.shape[1], 50), (0, 0, 0), -1)
        cv2.putText(match_panel, f"TOP {rank}: {match_name}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.putText(
            match_panel,
            f"dist={distance:.3f} id={canonical_table_id(match_name)}",
            (8, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
        panels.append(match_panel)

    canvas = np.hstack(panels)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)


def main() -> None:
    print("==========================================================")
    print(" TASK 3: BASELINE-STYLE TABLE RETRIEVAL (TOP-VIEW + TOP5) ")
    print("==========================================================\n")

    train_top_views = cache_top_views(TRAIN_DIR, TOP_VIEW_DIR / "train_top_views")
    val_top_views = cache_top_views(VAL_DIR, TOP_VIEW_DIR / "val_top_views")
    gallery_top_views = filter_gallery_excluding_table_groups(train_top_views, val_top_views)

    if not gallery_top_views:
        raise ValueError("Retrieval gallery is empty after excluding overlapping table groups.")

    print(f"Train top-views: {len(train_top_views)}")
    print(f"Validation top-views: {len(val_top_views)}")
    print(f"Gallery after table-group filter: {len(gallery_top_views)}")

    train_index = build_index_from_cache(gallery_top_views)

    random.seed(42)
    query_names = sorted(val_top_views)
    sample_queries = random.sample(query_names, min(5, len(query_names)))

    print("\nTop-5 retrieval examples:")
    for query_name in sample_queries:
        topk = retrieve_topk_tables(query_name, val_top_views, train_index, k=5)
        print(f"\nQuery: {query_name} (group={canonical_table_id(query_name)})")
        for rank, (match_name, distance) in enumerate(topk, start=1):
            print(f"  {rank}. {match_name} | group={canonical_table_id(match_name)} | dist={distance:.4f}")

        render_topk_strip(
            query_name=query_name,
            query_path=val_top_views[query_name],
            matches=topk,
            gallery_cache=gallery_top_views,
            output_path=OUTPUT_DIR / f"top5_{Path(query_name).stem}.jpg",
        )

    print(f"\nVisualizations saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
