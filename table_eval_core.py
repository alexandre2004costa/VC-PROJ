import argparse
import itertools
import json
import os
from pathlib import Path

import cv2
import numpy as np

from split_images_by_view import classify_image_path, extract_view_features
from table_logic import order_points


DEFAULT_COCO_PATH = "original/_annotations.coco.json"
DEFAULT_IMAGES_DIR = str(Path(DEFAULT_COCO_PATH).parent)
DEFAULT_MANUAL_TABLE_QUADS_PATH = "output/manual_table_annotations/manual_table_quads.json"
DOT_CATEGORY_NAME = "Dot"
DOT_POSITION_RATIO = 0.50
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
TABLE_REAL = {
    "long": {"carpet": 2540, "total": 2946},
    "short": {"carpet": 1270, "total": 1676},
}

MIN_DOT_POINTS = 8
MAX_PARALLEL_ANGLE_DEG = 90
DOT_FIT_REFINEMENT_ITERS = 3
DOT_SIDE_UNIT_PATTERNS = (
    (2, 1, 2, 1),
    (1, 2, 1, 2),
)
SIDE_ASSIGN_OVERFLOW_PENALTY = 0.12
SIDE_ASSIGN_REBALANCE_DELTA = 0.14
DOT_FIT_SEGMENT_WEIGHT = 1.0
DOT_FIT_SPACING_WEIGHT = 4.0
DOT_FIT_COUNT_WEIGHT = 1.0
DOT_LINE_FIT_INLIER_PX = 10.0
DOT_LINE_FIT_MIN_GROUP_SIZE = 2
DOT_LINE_FIT_REFINE_ITERS = 3
DOT_LINE_FIT_COUNT_WEIGHT = 2.0
DOT_QUAD_MIN_AREA_PX = 1000.0
PERSPECTIVE_TOP_EDGE_WEIGHT = 2.0
TABLE_OUTSIDE_DISTANCE_WEIGHT = 2.0
TABLE_INSIDE_DISTANCE_WEIGHT = 1.0

_MANUAL_TABLE_CACHE = {}


def make_view_bucket():
    return {
        "annotated_images": 0,
        "eligible_images": 0,
        "evaluated_images": 0,
        "skipped_missing_in_coco": 0,
        "skipped_insufficient_dots": 0,
        "failed_to_load": 0,
        "detection_failures": 0,
        "total_carpet_score": 0.0,
        "total_table_score": 0.0,
        "total_overall_score": 0.0,
    }


def get_view_bucket(summary, view_name):
    view_key = view_name if view_name else "unknown"
    buckets = summary.setdefault("by_view", {})
    bucket = buckets.get(view_key)
    if bucket is None:
        bucket = make_view_bucket()
        buckets[view_key] = bucket
    return bucket


def finalize_view_bucket(bucket):
    eligible_denom = float(bucket["eligible_images"]) if bucket["eligible_images"] else 1.0
    success_denom = float(bucket["evaluated_images"]) if bucket["evaluated_images"] else 1.0
    bucket["success_rate"] = (
        bucket["evaluated_images"] / eligible_denom if bucket["eligible_images"] else 0.0
    )
    bucket["mean_carpet_all_eligible"] = bucket["total_carpet_score"] / eligible_denom
    bucket["mean_table_all_eligible"] = bucket["total_table_score"] / eligible_denom
    bucket["mean_overall_all_eligible"] = bucket["total_overall_score"] / eligible_denom
    bucket["mean_carpet_success_only"] = bucket["total_carpet_score"] / success_denom
    bucket["mean_table_success_only"] = bucket["total_table_score"] / success_denom
    bucket["mean_overall_success_only"] = bucket["total_overall_score"] / success_denom


def image_lookup_keys(image_name):
    basename = os.path.basename(image_name).lower()
    stem = os.path.splitext(basename)[0]

    keys = {basename, stem}
    if ".rf." in stem:
        before_rf = stem.split(".rf.")[0]
        keys.add(before_rf)
        keys.add(before_rf.replace("_png", ""))
    else:
        keys.add(stem.split("_")[0])

    return keys


def load_manual_table_annotations(manual_json_path=DEFAULT_MANUAL_TABLE_QUADS_PATH):
    manual_json_path = str(manual_json_path)
    cached = _MANUAL_TABLE_CACHE.get(manual_json_path)
    if cached is not None:
        return cached

    path = Path(manual_json_path)
    if not path.is_file():
        _MANUAL_TABLE_CACHE[manual_json_path] = {}
        return {}

    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    records_by_key = {}
    for record in payload.get("images", []):
        quad_points = record.get("quad_points")
        if quad_points is None or len(quad_points) != 4:
            continue

        quad = order_points(np.array(quad_points, dtype=np.float32).reshape(4, 2)).astype(np.int32)
        candidates = set()
        for field in ("image_name", "image_path"):
            value = record.get(field)
            if value:
                candidates.update(image_lookup_keys(value))

        for key in candidates:
            records_by_key[key] = {
                "image_name": record.get("image_name"),
                "quad": quad,
            }

    _MANUAL_TABLE_CACHE[manual_json_path] = records_by_key
    return records_by_key


def get_manual_table_quad_for_image(image_path, manual_annotations=None):
    annotations = manual_annotations
    if annotations is None:
        annotations = load_manual_table_annotations()

    for key in image_lookup_keys(image_path):
        record = annotations.get(key)
        if record is not None:
            return record["quad"]
    return None


def load_coco_annotations(coco_json_path):
    with open(coco_json_path, "r", encoding="utf-8") as handle:
        coco = json.load(handle)

    categories = {cat["id"]: cat["name"] for cat in coco["categories"]}

    images_by_key = {}
    annotations_by_image = {}

    for img in coco["images"]:
        original_name = img.get("extra", {}).get("name", img["file_name"])
        info = {
            "id": img["id"],
            "file_name": img["file_name"],
            "original_name": original_name,
            "width": img["width"],
            "height": img["height"],
        }

        keys = {
            img["file_name"].lower(),
            os.path.splitext(img["file_name"])[0].lower(),
            original_name.lower(),
            os.path.splitext(original_name)[0].lower(),
        }

        stem = os.path.splitext(img["file_name"])[0]
        if ".rf." in stem:
            before_rf = stem.split(".rf.")[0]
            keys.add(before_rf.lower())
            keys.add(before_rf.replace("_png", "").lower())

        original_stem = os.path.splitext(original_name)[0]
        keys.add(original_stem.lower())

        for key in keys:
            images_by_key[key] = info

        annotations_by_image[img["id"]] = []

    for ann in coco["annotations"]:
        image_id = ann["image_id"]
        annotations_by_image.setdefault(image_id, []).append({
            "id": ann["id"],
            "category_id": ann["category_id"],
            "category_name": categories[ann["category_id"]],
            "bbox": [float(v) for v in ann["bbox"]],
            "area": float(ann["area"]),
        })

    return images_by_key, annotations_by_image, categories


def find_image_info(image_path, images_by_key):
    for key in image_lookup_keys(image_path):
        info = images_by_key.get(key)
        if info is not None:
            return info
    return None


def get_dot_centers_for_image(image_path, images_by_key, annotations_by_image):
    info = find_image_info(image_path, images_by_key)
    if info is None:
        return None, None

    dot_centers = []
    for ann in annotations_by_image.get(info["id"], []):
        if ann["category_name"] != DOT_CATEGORY_NAME:
            continue
        x, y, w, h = ann["bbox"]
        dot_centers.append([x + 0.5 * w, y + 0.5 * h])

    if not dot_centers:
        return info, None
    return info, np.array(dot_centers, dtype=np.float32)


def point_to_segment_distance(point, seg_p1, seg_p2):
    seg = seg_p2 - seg_p1
    seg_len_sq = float(np.dot(seg, seg))
    if seg_len_sq <= 1e-8:
        return float(np.linalg.norm(point - seg_p1))

    t = float(np.dot(point - seg_p1, seg) / seg_len_sq)
    t = max(0.0, min(1.0, t))
    closest = seg_p1 + t * seg
    return float(np.linalg.norm(point - closest))


def fit_line_from_points(points, fallback_p1, fallback_p2):
    if len(points) >= 2:
        vx, vy, x0, y0 = cv2.fitLine(
            np.array(points, dtype=np.float32),
            cv2.DIST_L2,
            0,
            0.01,
            0.01,
        )
        anchor = np.array([x0[0], y0[0]], dtype=np.float64)
        direction = np.array([vx[0], vy[0]], dtype=np.float64)
        direction /= max(np.linalg.norm(direction), 1e-8)
        return anchor, direction

    direction = (fallback_p2 - fallback_p1).astype(np.float64)
    norm = np.linalg.norm(direction)
    if norm < 1e-8:
        return None
    direction /= norm
    return fallback_p1.astype(np.float64), direction


def fit_quad_from_grouped_points(grouped_points, guide_quad):
    lines = []
    for i in range(4):
        p1 = guide_quad[i]
        p2 = guide_quad[(i + 1) % 4]
        line = fit_line_from_points(grouped_points[i], p1, p2)
        if line is None:
            return None
        lines.append(line)

    corners = []
    for i in range(4):
        p1, d1 = lines[i]
        p2, d2 = lines[(i + 1) % 4]
        pt = intersect_lines(p1, d1, p2, d2)
        if pt is None:
            return None
        corners.append(pt)

    return order_points(np.array(corners, dtype=np.float32)).astype(np.float64)


def fit_line_through_points(points):
    pts = np.array(points, dtype=np.float64)
    if len(pts) < 2:
        return None
    return fit_line_from_points(pts, pts[0], pts[-1])


def line_from_point_pair(point_a, point_b):
    point_a = np.array(point_a, dtype=np.float64)
    point_b = np.array(point_b, dtype=np.float64)
    direction = point_b - point_a
    norm = np.linalg.norm(direction)
    if norm < 1e-8:
        return None
    return point_a, direction / norm


def point_line_distance(point, line):
    anchor, direction = line
    normal = np.array([-direction[1], direction[0]], dtype=np.float64)
    return float(abs(np.dot(np.array(point, dtype=np.float64) - anchor, normal)))


def scaled_side_targets(n_points, side_units):
    unit_sum = float(sum(side_units))
    raw_counts = [n_points * units / unit_sum for units in side_units]
    counts = [int(np.floor(value)) for value in raw_counts]
    remaining = int(n_points - sum(counts))
    order = np.argsort([-(value - np.floor(value)) for value in raw_counts])
    for idx in order[:remaining]:
        counts[int(idx)] += 1
    return counts


def dot_side_count_penalty(counts):
    total = float(sum(counts))
    if total <= 0.0:
        return float("inf")

    best_penalty = float("inf")
    for side_units in DOT_SIDE_UNIT_PATTERNS:
        target_counts = [total * units / sum(side_units) for units in side_units]
        penalty = sum(abs(count - target) for count, target in zip(counts, target_counts))
        penalty += 0.5 * abs(counts[0] - counts[2])
        penalty += 0.5 * abs(counts[1] - counts[3])
        best_penalty = min(best_penalty, penalty)

    return best_penalty


def rebalance_ambiguous_assignments(costs, assignments, target_counts, max_delta):
    assignments = list(assignments)

    while True:
        current_counts = [assignments.count(side_idx) for side_idx in range(4)]
        overfull = [idx for idx in range(4) if current_counts[idx] > target_counts[idx]]
        underfull = [idx for idx in range(4) if current_counts[idx] < target_counts[idx]]
        if not overfull or not underfull:
            break

        best_move = None
        best_delta = max_delta
        for point_idx, current_side in enumerate(assignments):
            if current_side not in overfull:
                continue
            current_cost = costs[point_idx][current_side]
            for target_side in underfull:
                delta = costs[point_idx][target_side] - current_cost
                if delta <= best_delta:
                    best_delta = delta
                    best_move = (point_idx, target_side)

        if best_move is None:
            break

        point_idx, target_side = best_move
        assignments[point_idx] = target_side

    return assignments


def assign_points_to_quad_sides(
    points,
    guide_quad,
    side_units=None,
    overflow_penalty=SIDE_ASSIGN_OVERFLOW_PENALTY,
    max_rebalance_delta=SIDE_ASSIGN_REBALANCE_DELTA,
    return_assignments=False,
):
    unit_rect = np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ], dtype=np.float32)

    guide = order_points(np.array(guide_quad, dtype=np.float32).reshape(4, 2))
    homography = cv2.getPerspectiveTransform(guide, unit_rect)
    warped = cv2.perspectiveTransform(
        np.array(points, dtype=np.float32).reshape(1, -1, 2),
        homography,
    )[0]

    if side_units is None:
        side_units = (1, 1, 1, 1)
    target_counts = scaled_side_targets(len(points), side_units)

    costs = []
    confidence_order = []
    for point_idx, uv in enumerate(warped.astype(np.float64)):
        u, v = uv
        side_dists = [
            abs(v),
            abs(1.0 - u),
            abs(1.0 - v),
            abs(u),
        ]
        costs.append(side_dists)
        best = np.argsort(side_dists)
        confidence_order.append((side_dists[best[1]] - side_dists[best[0]], point_idx))

    confidence_order.sort(reverse=True)
    counts = [0, 0, 0, 0]
    assignments = [None] * len(points)
    for _, point_idx in confidence_order:
        adjusted = list(costs[point_idx])
        for side_idx in range(4):
            overflow = max(0, counts[side_idx] + 1 - target_counts[side_idx])
            adjusted[side_idx] += overflow_penalty * overflow
        chosen = int(np.argmin(adjusted))
        assignments[point_idx] = chosen
        counts[chosen] += 1

    assignments = rebalance_ambiguous_assignments(
        costs,
        assignments,
        target_counts,
        max_rebalance_delta,
    )

    grouped = [[] for _ in range(4)]
    for point, side_idx in zip(np.array(points, dtype=np.float64), assignments):
        grouped[int(side_idx)].append(point)

    if return_assignments:
        return grouped, [int(side_idx) for side_idx in assignments]
    return grouped


def intersect_lines(p1, d1, p2, d2):
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 1e-10:
        return None
    diff = p2 - p1
    t = (diff[0] * d2[1] - diff[1] * d2[0]) / cross
    return p1 + t * d1


def is_convex_ordered_quad(quad):
    pts = np.array(quad, dtype=np.float64).reshape(4, 2)
    signs = []
    for i in range(4):
        p1 = pts[i]
        p2 = pts[(i + 1) % 4]
        p3 = pts[(i + 2) % 4]
        cross = (p2[0] - p1[0]) * (p3[1] - p2[1]) - (p2[1] - p1[1]) * (p3[0] - p2[0])
        signs.append(cross)

    return all(value > 1e-6 for value in signs) or all(value < -1e-6 for value in signs)


def assign_points_to_ordered_quad_edges(points, quad):
    quad_pts = order_points(np.array(quad, dtype=np.float32).reshape(4, 2)).astype(np.float64)
    grouped = [[] for _ in range(4)]
    edge_errors = []

    for point in np.array(points, dtype=np.float64):
        distances = [
            point_to_segment_distance(point, quad_pts[i], quad_pts[(i + 1) % 4])
            for i in range(4)
        ]
        edge_idx = int(np.argmin(distances))
        grouped[edge_idx].append(point)
        edge_errors.append(float(distances[edge_idx]))

    mean_error = float(np.mean(edge_errors)) if edge_errors else float("inf")
    max_error = float(np.max(edge_errors)) if edge_errors else float("inf")
    return quad_pts, grouped, mean_error, max_error


def score_dot_quad_geometry(dot_points, quad):
    if quad is None:
        return float("inf"), None

    quad_pts, grouped, mean_error, _ = assign_points_to_ordered_quad_edges(dot_points, quad)
    score = mean_error + DOT_LINE_FIT_COUNT_WEIGHT * dot_side_count_penalty([len(points) for points in grouped])
    return score, (quad_pts, grouped)


def score_dot_quad_candidate(quad, dot_points, grouped_points, side_units):
    _, edges = quad_edge_geometry(quad)
    if edges is None:
        return float("inf")

    total_points = sum(len(points) for points in grouped_points)
    if total_points == 0:
        return float("inf")

    target_counts = scaled_side_targets(total_points, side_units)
    all_point_errors = []
    spacing_errors = []
    count_errors = []

    for point in np.array(dot_points, dtype=np.float64):
        all_point_errors.append(min(
            point_to_segment_distance(point, edge["p1"], edge["p2"])
            for edge in edges
        ))

    for edge_idx, (edge, points) in enumerate(zip(edges, grouped_points)):
        pts = np.array(points, dtype=np.float64)
        count_errors.append(abs(len(points) - target_counts[edge_idx]))

        if len(pts) == 0:
            spacing_errors.append(1.0)
            continue

        projections = np.sort((pts - edge["p1"]) @ edge["direction"])
        if len(projections) >= 3:
            gaps = np.diff(projections)
            gaps = gaps[gaps > 1e-6]
            if len(gaps) >= 2:
                spacing_errors.append(float(np.std(gaps) / max(np.mean(gaps), 1e-6)))
                continue

        spacing_errors.append(0.0)

    return (
        DOT_FIT_SEGMENT_WEIGHT * float(np.mean(all_point_errors))
        + DOT_FIT_SPACING_WEIGHT * float(np.mean(spacing_errors))
        + DOT_FIT_COUNT_WEIGHT * float(np.mean(count_errors))
    )


def fit_dot_quad_for_side_units(dot_points, initial_guide, side_units):
    guide = np.array(initial_guide, dtype=np.float64)
    grouped, assignments = assign_points_to_quad_sides(
        dot_points,
        guide,
        side_units=side_units,
        return_assignments=True,
    )

    best_quad = None
    best_grouped = grouped
    best_score = float("inf")

    for _ in range(DOT_FIT_REFINEMENT_ITERS):
        refined_quad = fit_quad_from_grouped_points(grouped, guide)
        if refined_quad is None:
            break

        candidate_score = score_dot_quad_candidate(refined_quad, dot_points, grouped, side_units)
        if candidate_score < best_score:
            best_quad = refined_quad
            best_grouped = [list(points) for points in grouped]
            best_score = candidate_score

        guide = refined_quad
        regrouped, new_assignments = assign_points_to_quad_sides(
            dot_points,
            guide,
            side_units=side_units,
            return_assignments=True,
        )
        if new_assignments == assignments:
            break

        grouped = regrouped
        assignments = new_assignments

    return best_quad, best_grouped, best_score


def fit_best_ransac_dot_line(points, inlier_threshold=DOT_LINE_FIT_INLIER_PX):
    pts = [np.array(point, dtype=np.float64) for point in points]
    best_line = None
    best_inliers = None
    best_support = None

    for idx_a, idx_b in itertools.combinations(range(len(pts)), 2):
        candidate_line = line_from_point_pair(pts[idx_a], pts[idx_b])
        if candidate_line is None:
            continue

        candidate_dists = np.array([point_line_distance(point, candidate_line) for point in pts], dtype=np.float64)
        inliers = np.flatnonzero(candidate_dists <= inlier_threshold)
        if len(inliers) < DOT_LINE_FIT_MIN_GROUP_SIZE:
            continue

        refined_line = fit_line_through_points([pts[index] for index in inliers])
        if refined_line is None:
            continue

        refined_dists = np.array([point_line_distance(point, refined_line) for point in pts], dtype=np.float64)
        refined_inliers = np.flatnonzero(refined_dists <= inlier_threshold)
        if len(refined_inliers) < DOT_LINE_FIT_MIN_GROUP_SIZE:
            continue

        support = (
            len(refined_inliers),
            -float(np.mean(refined_dists[refined_inliers])),
        )
        if best_support is None or support > best_support:
            best_support = support
            best_line = refined_line
            best_inliers = [int(index) for index in refined_inliers]

    if best_line is None:
        return None, None
    return best_line, best_inliers


def fit_ordered_dot_quad_from_lines(lines, dot_points):
    best_score = float("inf")
    best_quad = None
    best_grouped = None

    for permutation in itertools.permutations(range(4)):
        corners = []
        valid = True
        for i in range(4):
            line_a = lines[permutation[i]]
            line_b = lines[permutation[(i + 1) % 4]]
            corner = intersect_lines(line_a[0], line_a[1], line_b[0], line_b[1])
            if corner is None:
                valid = False
                break
            corners.append(corner)

        if not valid:
            continue

        quad_pts = np.array(corners, dtype=np.float64)
        if abs(cv2.contourArea(quad_pts.astype(np.float32))) < DOT_QUAD_MIN_AREA_PX:
            continue
        if not is_convex_ordered_quad(quad_pts):
            continue

        ordered_quad, grouped, mean_error, _ = assign_points_to_ordered_quad_edges(dot_points, quad_pts)
        if min(len(points) for points in grouped) < DOT_LINE_FIT_MIN_GROUP_SIZE:
            continue

        score = mean_error + DOT_LINE_FIT_COUNT_WEIGHT * dot_side_count_penalty([len(points) for points in grouped])
        if score < best_score:
            best_score = score
            best_quad = ordered_quad
            best_grouped = grouped

    if best_quad is None:
        return None, None, float("inf")
    return best_quad, best_grouped, best_score


def fit_dot_quad_from_lines(dot_points, inlier_threshold=DOT_LINE_FIT_INLIER_PX):
    remaining = [np.array(point, dtype=np.float64) for point in dot_points]
    discovered_lines = []

    for _ in range(4):
        if len(remaining) < DOT_LINE_FIT_MIN_GROUP_SIZE:
            return None, None, float("inf")

        line, inliers = fit_best_ransac_dot_line(remaining, inlier_threshold=inlier_threshold)
        if line is None or inliers is None:
            return None, None, float("inf")

        discovered_lines.append(line)
        kept_points = []
        dropped = set(inliers)
        for point_idx, point in enumerate(remaining):
            if point_idx not in dropped:
                kept_points.append(point)
        remaining = kept_points

    best_quad, best_grouped, best_score = fit_ordered_dot_quad_from_lines(discovered_lines, dot_points)
    if best_quad is None:
        return None, None, float("inf")

    for _ in range(DOT_LINE_FIT_REFINE_ITERS):
        if any(len(points) < DOT_LINE_FIT_MIN_GROUP_SIZE for points in best_grouped):
            break

        refined_lines = []
        for points in best_grouped:
            refined_line = fit_line_through_points(points)
            if refined_line is None:
                refined_lines = None
                break
            refined_lines.append(refined_line)
        if refined_lines is None:
            break

        refined_quad, refined_grouped, refined_score = fit_ordered_dot_quad_from_lines(refined_lines, dot_points)
        if refined_quad is None:
            break

        best_quad = refined_quad
        best_grouped = refined_grouped
        if refined_score >= best_score - 1e-6:
            best_score = refined_score
            break

        best_score = refined_score

    return best_quad, best_grouped, best_score


def fit_dot_quad(dot_centers, view="unknown", view_features=None):
    pts = np.array(dot_centers, dtype=np.float32)
    if len(pts) < MIN_DOT_POINTS:
        return None, None

    hull = cv2.convexHull(pts.reshape(-1, 1, 2))
    peri = cv2.arcLength(hull, True)
    approx = cv2.approxPolyDP(hull, 0.04 * peri, True)

    if len(approx) == 4:
        guide = approx.reshape(4, 2)
    else:
        rect = cv2.minAreaRect(hull)
        guide = cv2.boxPoints(rect)

    guide = order_points(guide).astype(np.float64)
    best_quad = None
    best_grouped = None
    best_score = float("inf")

    for side_units in DOT_SIDE_UNIT_PATTERNS:
        candidate_quad, candidate_groups, candidate_score = fit_dot_quad_for_side_units(
            pts,
            guide,
            side_units,
        )
        if candidate_groups is not None and best_grouped is None:
            best_grouped = candidate_groups
        if candidate_quad is None:
            continue
        geometry_score, geometry_info = score_dot_quad_geometry(pts, candidate_quad)
        if geometry_info is not None and geometry_score < best_score:
            ordered_quad, ordered_groups = geometry_info
            best_quad = ordered_quad
            best_grouped = ordered_groups
            best_score = geometry_score

    line_quad, line_groups, line_score = fit_dot_quad_from_lines(pts)
    if line_quad is not None and line_score < best_score:
        best_quad = line_quad
        best_grouped = line_groups
        best_score = line_score

    if best_quad is None:
        return None, best_grouped

    ordered_quad, ordered_groups, _, _ = assign_points_to_ordered_quad_edges(pts, best_quad)
    quad = ordered_quad.astype(np.int32).reshape(-1, 1, 2)
    best_grouped = ordered_groups
    return quad, best_grouped


def build_reference_quads_from_dot_quad(dot_quad, table_real, dot_position_ratio=DOT_POSITION_RATIO):
    carpet_long = float(table_real["long"]["carpet"])
    carpet_short = float(table_real["short"]["carpet"])
    table_long = float(table_real["long"]["total"])
    table_short = float(table_real["short"]["total"])

    dot_long = carpet_long + dot_position_ratio * (table_long - carpet_long)
    dot_short = carpet_short + dot_position_ratio * (table_short - carpet_short)

    dot_rect = np.array([
        [0.0, 0.0],
        [dot_long, 0.0],
        [dot_long, dot_short],
        [0.0, dot_short],
    ], dtype=np.float32)

    carpet_margin_x = 0.5 * (dot_long - carpet_long)
    carpet_margin_y = 0.5 * (dot_short - carpet_short)
    carpet_rect = np.array([
        [carpet_margin_x, carpet_margin_y],
        [carpet_margin_x + carpet_long, carpet_margin_y],
        [carpet_margin_x + carpet_long, carpet_margin_y + carpet_short],
        [carpet_margin_x, carpet_margin_y + carpet_short],
    ], dtype=np.float32)

    table_margin_x = 0.5 * (table_long - dot_long)
    table_margin_y = 0.5 * (table_short - dot_short)
    table_rect = np.array([
        [-table_margin_x, -table_margin_y],
        [dot_long + table_margin_x, -table_margin_y],
        [dot_long + table_margin_x, dot_short + table_margin_y],
        [-table_margin_x, dot_short + table_margin_y],
    ], dtype=np.float32)

    dot_quad_pts = order_points(dot_quad.reshape(4, 2)).astype(np.float32)
    homography = cv2.getPerspectiveTransform(dot_rect, dot_quad_pts)

    carpet_quad = cv2.perspectiveTransform(carpet_rect.reshape(1, -1, 2), homography)[0]
    table_quad = cv2.perspectiveTransform(table_rect.reshape(1, -1, 2), homography)[0]

    carpet_quad = order_points(carpet_quad).astype(np.int32).reshape(-1, 1, 2)
    table_quad = order_points(table_quad).astype(np.int32).reshape(-1, 1, 2)
    return carpet_quad, table_quad


def quad_edge_directions(quad):
    if quad is None:
        return None

    pts = order_points(np.array(quad, dtype=np.float32).reshape(4, 2))
    directions = []
    for i in range(4):
        edge = pts[(i + 1) % 4] - pts[i]
        length = float(np.linalg.norm(edge))
        if length < 1e-8:
            return None
        directions.append(edge / length)
    return directions


def quad_edge_geometry(quad):
    if quad is None:
        return None, None

    pts = order_points(np.array(quad, dtype=np.float32).reshape(4, 2)).astype(np.float64)
    centroid = pts.mean(axis=0)
    edges = []

    for i in range(4):
        p1 = pts[i]
        p2 = pts[(i + 1) % 4]
        edge = p2 - p1
        length = float(np.linalg.norm(edge))
        if length < 1e-8:
            return pts, None

        direction = edge / length
        normal = np.array([-direction[1], direction[0]], dtype=np.float64)
        mid = 0.5 * (p1 + p2)
        if np.dot(normal, mid - centroid) < 0:
            normal = -normal

        edges.append({
            "p1": p1,
            "p2": p2,
            "direction": direction,
            "normal": normal,
            "length": length,
        })

    return pts, edges


def dot_side_scales(dot_quad, dot_groups):
    _, dot_edges = quad_edge_geometry(dot_quad)
    if dot_edges is None:
        return None

    scales = []
    for edge, points in zip(dot_edges, dot_groups):
        pts = np.array(points, dtype=np.float64)
        if len(pts) >= 2:
            projections = np.sort((pts - edge["p1"]) @ edge["direction"])
            diffs = np.diff(projections)
            diffs = diffs[diffs > 1e-6]
            if len(diffs) > 0:
                scales.append(float(np.median(diffs)))
                continue

        scales.append(float(edge["length"] / max(len(points) + 1, 1)))

    return [max(scale, 1.0) for scale in scales]


def quad_quality(pred_quad, gt_quad, expected_relation, reference_scales=None, edge_weights=None):
    pred_pts, pred_edges = quad_edge_geometry(pred_quad)
    gt_pts, gt_edges = quad_edge_geometry(gt_quad)

    if pred_edges is None or gt_edges is None:
        return {
            "mean_angle_deg": float("inf"),
            "mean_distance_px": float("inf"),
            "mean_violation_px": float("inf"),
            "edge_angles_deg": [180.0, 180.0, 180.0, 180.0],
            "edge_distances_px": [float("inf"), float("inf"), float("inf"), float("inf")],
            "edge_violation_px": [float("inf"), float("inf"), float("inf"), float("inf")],
            "edge_parallel_scores": [0.0, 0.0, 0.0, 0.0],
            "edge_distance_scores": [0.0, 0.0, 0.0, 0.0],
            "edge_relation_scores": [0.0, 0.0, 0.0, 0.0],
            "score": 0.0,
        }

    edge_parallel_scores = []
    edge_distance_scores = []
    edge_relation_scores = []
    edge_angles_deg = []
    edge_distances_px = []
    edge_violation_px = []

    for edge_idx, (pred_edge, gt_edge) in enumerate(zip(pred_edges, gt_edges)):
        pred_dir = pred_edge["direction"]
        gt_dir = gt_edge["direction"]
        parallel_cos = float(np.clip(abs(np.dot(pred_dir, gt_dir)), 0.0, 1.0))
        angle_deg = float(np.degrees(np.arccos(parallel_cos)))
        parallel_score = max(0.0, 1.0 - angle_deg / MAX_PARALLEL_ANGLE_DEG)

        d1 = float(np.dot(pred_edge["p1"] - gt_edge["p1"], gt_edge["normal"]))
        d2 = float(np.dot(pred_edge["p2"] - gt_edge["p1"], gt_edge["normal"]))
        max_abs_distance = max(abs(d1), abs(d2))

        if expected_relation == "inside":
            violation = max(max(0.0, d1), max(0.0, d2))
        elif expected_relation == "outside":
            violation = max(max(0.0, -d1), max(0.0, -d2))
        else:
            violation = 0.0

        ref_scale = gt_edge["length"]
        if reference_scales is not None and edge_idx < len(reference_scales):
            ref_scale = max(float(reference_scales[edge_idx]), 1.0)

        distance_score = ref_scale / (ref_scale + max_abs_distance)
        base_relation_score = ref_scale / (ref_scale + violation)
        relation_score = base_relation_score * base_relation_score

        edge_parallel_scores.append(parallel_score)
        edge_distance_scores.append(distance_score)
        edge_relation_scores.append(relation_score)
        edge_angles_deg.append(angle_deg)
        edge_distances_px.append(max_abs_distance)
        edge_violation_px.append(violation)

    edge_scores = [
        parallel * relation * distance
        for parallel, relation, distance in zip(
            edge_parallel_scores,
            edge_relation_scores,
            edge_distance_scores,
        )
    ]
    if edge_weights is None:
        edge_weights = [1.0] * len(edge_scores)
    score = float(np.average(edge_scores, weights=edge_weights))
    mean_angle_deg = float(np.mean(edge_angles_deg))
    mean_distance_px = float(np.mean(edge_distances_px))
    mean_violation_px = float(np.mean(edge_violation_px))
    return {
        "mean_angle_deg": mean_angle_deg,
        "mean_distance_px": mean_distance_px,
        "mean_violation_px": mean_violation_px,
        "edge_angles_deg": edge_angles_deg,
        "edge_distances_px": edge_distances_px,
        "edge_violation_px": edge_violation_px,
        "edge_parallel_scores": edge_parallel_scores,
        "edge_distance_scores": edge_distance_scores,
        "edge_relation_scores": edge_relation_scores,
        "score": score,
    }


def quad_gap_quality(pred_quad, anchor_quad, reference_quad, reference_scales=None, edge_weights=None):
    _, pred_edges = quad_edge_geometry(pred_quad)
    _, anchor_edges = quad_edge_geometry(anchor_quad)
    _, ref_edges = quad_edge_geometry(reference_quad)

    if pred_edges is None or anchor_edges is None or ref_edges is None:
        return {
            "mean_angle_deg": float("inf"),
            "mean_distance_px": float("inf"),
            "mean_violation_px": float("inf"),
            "mean_gap_error_px": float("inf"),
            "edge_angles_deg": [180.0, 180.0, 180.0, 180.0],
            "edge_distances_px": [float("inf"), float("inf"), float("inf"), float("inf")],
            "edge_violation_px": [float("inf"), float("inf"), float("inf"), float("inf")],
            "edge_gap_error_px": [float("inf"), float("inf"), float("inf"), float("inf")],
            "edge_parallel_scores": [0.0, 0.0, 0.0, 0.0],
            "edge_distance_scores": [0.0, 0.0, 0.0, 0.0],
            "edge_relation_scores": [0.0, 0.0, 0.0, 0.0],
            "edge_signed_distance_px": [float("inf"), float("inf"), float("inf"), float("inf")],
            "edge_outside_error_px": [float("inf"), float("inf"), float("inf"), float("inf")],
            "edge_inside_error_px": [float("inf"), float("inf"), float("inf"), float("inf")],
            "edge_weighted_distance_px": [float("inf"), float("inf"), float("inf"), float("inf")],
            "mean_signed_distance_px": float("inf"),
            "mean_outside_error_px": float("inf"),
            "mean_inside_error_px": float("inf"),
            "mean_weighted_distance_px": float("inf"),
            "score": 0.0,
        }

    edge_parallel_scores = []
    edge_distance_scores = []
    edge_relation_scores = []
    edge_angles_deg = []
    edge_distances_px = []
    edge_violation_px = []
    edge_gap_error_px = []
    edge_signed_distance_px = []
    edge_outside_error_px = []
    edge_inside_error_px = []
    edge_weighted_distance_px = []

    for edge_idx, (pred_edge, anchor_edge, ref_edge) in enumerate(zip(pred_edges, anchor_edges, ref_edges)):
        pred_dir = pred_edge["direction"]
        ref_dir = ref_edge["direction"]
        parallel_cos = float(np.clip(abs(np.dot(pred_dir, ref_dir)), 0.0, 1.0))
        angle_deg = float(np.degrees(np.arccos(parallel_cos)))
        parallel_score = max(0.0, 1.0 - angle_deg / MAX_PARALLEL_ANGLE_DEG)

        pred_d1 = float(np.dot(pred_edge["p1"] - anchor_edge["p1"], anchor_edge["normal"]))
        pred_d2 = float(np.dot(pred_edge["p2"] - anchor_edge["p1"], anchor_edge["normal"]))
        ref_d1 = float(np.dot(ref_edge["p1"] - anchor_edge["p1"], anchor_edge["normal"]))
        ref_d2 = float(np.dot(ref_edge["p2"] - anchor_edge["p1"], anchor_edge["normal"]))

        signed_distance = 0.5 * ((pred_d1 - ref_d1) + (pred_d2 - ref_d2))
        abs_distance = abs(signed_distance)
        outside_error = max(0.0, signed_distance)
        inside_error = max(0.0, -signed_distance)
        weighted_distance = (
            TABLE_OUTSIDE_DISTANCE_WEIGHT * outside_error
            + TABLE_INSIDE_DISTANCE_WEIGHT * inside_error
        )

        ref_scale = anchor_edge["length"]
        if reference_scales is not None and edge_idx < len(reference_scales):
            ref_scale = max(float(reference_scales[edge_idx]), 1.0)

        distance_score = ref_scale / (ref_scale + weighted_distance)
        relation_score = 1.0

        edge_parallel_scores.append(parallel_score)
        edge_distance_scores.append(distance_score)
        edge_relation_scores.append(relation_score)
        edge_angles_deg.append(angle_deg)
        edge_distances_px.append(abs_distance)
        edge_violation_px.append(weighted_distance)
        edge_gap_error_px.append(abs_distance)
        edge_signed_distance_px.append(signed_distance)
        edge_outside_error_px.append(outside_error)
        edge_inside_error_px.append(inside_error)
        edge_weighted_distance_px.append(weighted_distance)

    edge_scores = [
        parallel * relation * distance
        for parallel, relation, distance in zip(
            edge_parallel_scores,
            edge_relation_scores,
            edge_distance_scores,
        )
    ]
    if edge_weights is None:
        edge_weights = [1.0] * len(edge_scores)
    score = float(np.average(edge_scores, weights=edge_weights))

    return {
        "mean_angle_deg": float(np.mean(edge_angles_deg)),
        "mean_distance_px": float(np.mean(edge_distances_px)),
        "mean_violation_px": float(np.mean(edge_violation_px)),
        "mean_gap_error_px": float(np.mean(edge_gap_error_px)),
        "mean_signed_distance_px": float(np.mean(edge_signed_distance_px)),
        "mean_outside_error_px": float(np.mean(edge_outside_error_px)),
        "mean_inside_error_px": float(np.mean(edge_inside_error_px)),
        "mean_weighted_distance_px": float(np.mean(edge_weighted_distance_px)),
        "edge_angles_deg": edge_angles_deg,
        "edge_distances_px": edge_distances_px,
        "edge_violation_px": edge_violation_px,
        "edge_gap_error_px": edge_gap_error_px,
        "edge_signed_distance_px": edge_signed_distance_px,
        "edge_outside_error_px": edge_outside_error_px,
        "edge_inside_error_px": edge_inside_error_px,
        "edge_weighted_distance_px": edge_weighted_distance_px,
        "edge_parallel_scores": edge_parallel_scores,
        "edge_distance_scores": edge_distance_scores,
        "edge_relation_scores": edge_relation_scores,
        "score": score,
    }


def score_detected_quads(
    image_path,
    pred_carpet,
    pred_table,
    images_by_key,
    annotations_by_image,
):
    info, dot_centers = get_dot_centers_for_image(image_path, images_by_key, annotations_by_image)
    if info is None:
        raise ValueError("Image not found in COCO annotations")
    if dot_centers is None or len(dot_centers) < MIN_DOT_POINTS:
        raise ValueError(f"Not enough dot annotations ({0 if dot_centers is None else len(dot_centers)})")

    try:
        dot_view = classify_image_path(image_path)
        dot_view_features = extract_view_features(image_path)
    except Exception:
        dot_view = "unknown"
        dot_view_features = None

    dot_quad, dot_groups = fit_dot_quad(dot_centers, view=dot_view, view_features=dot_view_features)
    if dot_quad is None:
        raise ValueError("Failed to fit a quadrilateral from dot annotations")

    reference_scales = dot_side_scales(dot_quad, dot_groups)
    _, ref_table_quad = build_reference_quads_from_dot_quad(dot_quad, TABLE_REAL)
    manual_table_quad = get_manual_table_quad_for_image(image_path)
    gt_table_quad = manual_table_quad if manual_table_quad is not None else ref_table_quad
    table_reference_source = "manual_table_quad" if manual_table_quad is not None else "dot_derived_table_quad"
    table_edge_weights = [1.0, 1.0, 1.0, 1.0]
    if dot_view in ("front", "side"):
        table_edge_weights[0] = PERSPECTIVE_TOP_EDGE_WEIGHT

    carpet_metrics = quad_quality(
        pred_carpet,
        dot_quad,
        expected_relation="inside",
        reference_scales=reference_scales,
    )
    table_metrics = quad_gap_quality(
        pred_table,
        dot_quad,
        gt_table_quad,
        reference_scales=reference_scales,
        edge_weights=table_edge_weights,
    )
    overall_score = 0.5 * (carpet_metrics["score"] + table_metrics["score"])

    return {
        "image": os.path.basename(image_path),
        "dot_count": len(dot_centers),
        "dot_centers": dot_centers,
        "dot_groups": dot_groups,
        "dot_view": dot_view,
        "dot_quad": dot_quad,
        "ref_table_quad": gt_table_quad,
        "dot_derived_table_quad": ref_table_quad,
        "manual_table_quad": manual_table_quad,
        "table_reference_source": table_reference_source,
        "pred_carpet": pred_carpet,
        "pred_table": pred_table,
        "carpet_score": carpet_metrics["score"],
        "table_score": table_metrics["score"],
        "overall_score": overall_score,
        "carpet_mean_angle_deg": carpet_metrics["mean_angle_deg"],
        "carpet_mean_distance_px": carpet_metrics["mean_distance_px"],
        "carpet_mean_violation_px": carpet_metrics["mean_violation_px"],
        "table_mean_angle_deg": table_metrics["mean_angle_deg"],
        "table_mean_distance_px": table_metrics["mean_distance_px"],
        "table_mean_violation_px": table_metrics["mean_violation_px"],
        "table_mean_signed_distance_px": table_metrics["mean_signed_distance_px"],
        "table_mean_outside_error_px": table_metrics["mean_outside_error_px"],
        "table_mean_inside_error_px": table_metrics["mean_inside_error_px"],
        "table_mean_weighted_distance_px": table_metrics["mean_weighted_distance_px"],
        "carpet_metrics": carpet_metrics,
        "table_metrics": table_metrics,
    }


def score_detected_carpet(
    image_path,
    pred_carpet,
    images_by_key,
    annotations_by_image,
):
    info, dot_centers = get_dot_centers_for_image(image_path, images_by_key, annotations_by_image)
    if info is None:
        raise ValueError("Image not found in COCO annotations")
    if dot_centers is None or len(dot_centers) < MIN_DOT_POINTS:
        raise ValueError(f"Not enough dot annotations ({0 if dot_centers is None else len(dot_centers)})")

    try:
        dot_view = classify_image_path(image_path)
        dot_view_features = extract_view_features(image_path)
    except Exception:
        dot_view = "unknown"
        dot_view_features = None

    dot_quad, dot_groups = fit_dot_quad(dot_centers, view=dot_view, view_features=dot_view_features)
    if dot_quad is None:
        raise ValueError("Failed to fit a quadrilateral from dot annotations")

    reference_scales = dot_side_scales(dot_quad, dot_groups)

    carpet_metrics = quad_quality(
        pred_carpet,
        dot_quad,
        expected_relation="inside",
        reference_scales=reference_scales,
    )

    return {
        "image": os.path.basename(image_path),
        "dot_count": len(dot_centers),
        "dot_centers": dot_centers,
        "dot_groups": dot_groups,
        "dot_view": dot_view,
        "dot_quad": dot_quad,
        "pred_carpet": pred_carpet,
        "carpet_score": carpet_metrics["score"],
        "carpet_mean_angle_deg": carpet_metrics["mean_angle_deg"],
        "carpet_mean_distance_px": carpet_metrics["mean_distance_px"],
        "carpet_mean_violation_px": carpet_metrics["mean_violation_px"],
        "carpet_metrics": carpet_metrics,
    }


def collect_image_paths(images_dir, limit=None):
    images_path = Path(images_dir)
    if not images_path.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    paths = sorted(
        path
        for path in images_path.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if limit is not None:
        paths = paths[:limit]
    return [str(path) for path in paths]


def load_eval_params(params_json_path):
    if params_json_path is None:
        return {}

    payload = json.loads(Path(params_json_path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("best_params"), dict):
        return payload["best_params"]
    if isinstance(payload, dict):
        return payload

    raise ValueError(f"Unsupported params JSON format in {params_json_path}")


def format_eval_status(prefix, index, total, image_name, detail):
    return f"[{index}/{total}] {image_name}: {prefix} {detail}".rstrip()


def evaluate_dataset(image_paths, images_by_key, annotations_by_image, detect_table_fn, params, summary_only=False):
    total_images = len(image_paths)
    summary = {
        "total_images": total_images,
        "annotated_images": 0,
        "eligible_images": 0,
        "evaluated_images": 0,
        "skipped_missing_in_coco": 0,
        "skipped_insufficient_dots": 0,
        "failed_to_load": 0,
        "detection_failures": 0,
        "total_carpet_score": 0.0,
        "total_table_score": 0.0,
        "total_overall_score": 0.0,
        "skipped": [],
        "failures": [],
        "results": [],
        "by_view": {},
    }

    for index, image_path in enumerate(image_paths, start=1):
        image_name = os.path.basename(image_path)
        info, dot_centers = get_dot_centers_for_image(image_path, images_by_key, annotations_by_image)
        try:
            image_view = classify_image_path(image_path)
        except Exception:
            image_view = "unknown"
        view_bucket = get_view_bucket(summary, image_view)

        if info is None:
            summary["skipped_missing_in_coco"] += 1
            view_bucket["skipped_missing_in_coco"] += 1
            reason = "image not found in COCO annotations"
            summary["skipped"].append({"image": image_name, "reason": reason})
            if not summary_only:
                print(format_eval_status("SKIP", index, total_images, image_name, reason))
            continue

        summary["annotated_images"] += 1
        view_bucket["annotated_images"] += 1

        dot_count = 0 if dot_centers is None else len(dot_centers)
        if dot_centers is None or dot_count < MIN_DOT_POINTS:
            reason = f"only {dot_count} dots (need >= {MIN_DOT_POINTS})"
            summary["skipped_insufficient_dots"] += 1
            view_bucket["skipped_insufficient_dots"] += 1
            summary["skipped"].append({"image": image_name, "reason": reason})
            if not summary_only:
                print(format_eval_status("SKIP", index, total_images, image_name, reason))
            continue

        summary["eligible_images"] += 1
        view_bucket["eligible_images"] += 1

        image = cv2.imread(image_path)
        if image is None:
            reason = "failed to load image"
            summary["failed_to_load"] += 1
            summary["detection_failures"] += 1
            view_bucket["failed_to_load"] += 1
            view_bucket["detection_failures"] += 1
            summary["failures"].append({"image": image_name, "reason": reason})
            if not summary_only:
                print(format_eval_status("FAIL", index, total_images, image_name, reason))
            continue

        try:
            pred_table, pred_carpet, *_ = detect_table_fn(image, params)
            if pred_carpet is None:
                raise ValueError("carpet detection returned no quad")
            if pred_table is None:
                raise ValueError("table detection returned no quad")

            score_info = score_detected_quads(
                image_path=image_path,
                pred_carpet=pred_carpet,
                pred_table=pred_table,
                images_by_key=images_by_key,
                annotations_by_image=annotations_by_image,
            )
        except Exception as exc:
            reason = str(exc)
            summary["detection_failures"] += 1
            view_bucket["detection_failures"] += 1
            summary["failures"].append({"image": image_name, "reason": reason})
            if not summary_only:
                print(format_eval_status("FAIL", index, total_images, image_name, reason))
            continue

        carpet_score = float(score_info["carpet_score"])
        table_score = float(score_info["table_score"])
        overall_score = float(score_info["overall_score"])
        result_view = score_info.get("dot_view", image_view)
        result_bucket = get_view_bucket(summary, result_view)
        summary["evaluated_images"] += 1
        summary["total_carpet_score"] += carpet_score
        summary["total_table_score"] += table_score
        summary["total_overall_score"] += overall_score
        result_bucket["evaluated_images"] += 1
        result_bucket["total_carpet_score"] += carpet_score
        result_bucket["total_table_score"] += table_score
        result_bucket["total_overall_score"] += overall_score
        summary["results"].append({
            "image": image_name,
            "view": result_view,
            "dot_count": int(score_info["dot_count"]),
            "carpet_score": carpet_score,
            "table_score": table_score,
            "overall_score": overall_score,
        })

        if not summary_only:
            print(
                format_eval_status(
                    "OK",
                    index,
                    total_images,
                    image_name,
                    (
                        f"dots={score_info['dot_count']}  "
                        f"carpet={carpet_score:.3f}  "
                        f"table={table_score:.3f}  "
                        f"overall={overall_score:.3f}"
                    ),
                )
            )

    eligible_denom = float(summary["eligible_images"]) if summary["eligible_images"] else 1.0
    success_denom = float(summary["evaluated_images"]) if summary["evaluated_images"] else 1.0

    summary["success_rate"] = (
        summary["evaluated_images"] / eligible_denom if summary["eligible_images"] else 0.0
    )
    summary["mean_carpet_all_eligible"] = summary["total_carpet_score"] / eligible_denom
    summary["mean_table_all_eligible"] = summary["total_table_score"] / eligible_denom
    summary["mean_overall_all_eligible"] = summary["total_overall_score"] / eligible_denom
    summary["mean_carpet_success_only"] = summary["total_carpet_score"] / success_denom
    summary["mean_table_success_only"] = summary["total_table_score"] / success_denom
    summary["mean_overall_success_only"] = summary["total_overall_score"] / success_denom
    for bucket in summary["by_view"].values():
        finalize_view_bucket(bucket)
    return summary


def print_eval_summary(summary):
    print("\nDataset summary")
    print(f"  total_images:              {summary['total_images']}")
    print(f"  annotated_images:          {summary['annotated_images']}")
    print(f"  eligible_images:           {summary['eligible_images']} (>= {MIN_DOT_POINTS} dots)")
    print(f"  evaluated_images:          {summary['evaluated_images']}")
    print(f"  skipped_missing_in_coco:   {summary['skipped_missing_in_coco']}")
    print(f"  skipped_insufficient_dots: {summary['skipped_insufficient_dots']}")
    print(f"  failed_to_load:            {summary['failed_to_load']}")
    print(f"  detection_failures:        {summary['detection_failures']}")
    print(f"  success_rate:              {summary['success_rate']:.3f}")

    print("\nMean scores over all eligible images")
    print("  detection failures count as 0.0 here")
    print(f"  carpet:  {summary['mean_carpet_all_eligible']:.4f}")
    print(f"  table:   {summary['mean_table_all_eligible']:.4f}")
    print(f"  overall: {summary['mean_overall_all_eligible']:.4f}")

    if summary["evaluated_images"]:
        print("\nMean scores over successful evaluations only")
        print(f"  carpet:  {summary['mean_carpet_success_only']:.4f}")
        print(f"  table:   {summary['mean_table_success_only']:.4f}")
        print(f"  overall: {summary['mean_overall_success_only']:.4f}")

    if summary["by_view"]:
        print("\nPer-view summary")
        for view_name in sorted(summary["by_view"]):
            bucket = summary["by_view"][view_name]
            print(f"  {view_name}")
            print(f"    eligible:   {bucket['eligible_images']}")
            print(f"    evaluated:  {bucket['evaluated_images']}")
            print(f"    success:    {bucket['success_rate']:.3f}")
            print(f"    carpet/all: {bucket['mean_carpet_all_eligible']:.4f}")
            print(f"    table/all:  {bucket['mean_table_all_eligible']:.4f}")
            print(f"    overall/all:{bucket['mean_overall_all_eligible']:.4f}")
            if bucket["evaluated_images"]:
                print(f"    carpet/ok:  {bucket['mean_carpet_success_only']:.4f}")
                print(f"    table/ok:   {bucket['mean_table_success_only']:.4f}")
                print(f"    overall/ok: {bucket['mean_overall_success_only']:.4f}")

    if summary["failures"]:
        print("\nFirst failures")
        for failure in summary["failures"][:5]:
            print(f"  {failure['image']}: {failure['reason']}")

    if summary["skipped"]:
        print("\nFirst skipped images")
        for skipped in summary["skipped"][:5]:
            print(f"  {skipped['image']}: {skipped['reason']}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run table/carpet evaluation across a dataset and print per-image plus aggregate metrics."
    )
    parser.add_argument("--images-dir", default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--coco-json", default=DEFAULT_COCO_PATH)
    parser.add_argument("--params-json", default=None, help="JSON file with detector params or Optuna best_params.")
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate the first N images.")
    parser.add_argument("--summary-only", action="store_true", help="Skip per-image lines and print only the summary.")
    return parser.parse_args()


def main():
    args = parse_args()

    from table_logic import DEFAULTS as DETECT_DEFAULTS, detect_table

    params = DETECT_DEFAULTS.copy()
    params.update(load_eval_params(args.params_json))

    images_by_key, annotations_by_image, _ = load_coco_annotations(args.coco_json)
    image_paths = collect_image_paths(args.images_dir, limit=args.limit)
    if not image_paths:
        raise SystemExit(f"No images found in {args.images_dir}")

    print(f"Loaded {len(image_paths)} image(s) from {args.images_dir}")
    print(f"Using COCO annotations from {args.coco_json}")
    if args.params_json is not None:
        print(f"Loaded params from {args.params_json}")

    print("Using fixed params:")
    for key in sorted(params):
        print(f"  {key}: {params[key]}")
    summary = evaluate_dataset(
        image_paths=image_paths,
        images_by_key=images_by_key,
        annotations_by_image=annotations_by_image,
        detect_table_fn=detect_table,
        params=params,
        summary_only=args.summary_only,
    )
    print_eval_summary(summary)


if __name__ == "__main__":
    main()
