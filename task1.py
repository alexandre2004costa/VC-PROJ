"""Self-contained 8-ball pool detection and classification pipeline.

This file bundles the project modules needed by the final submission: view
classification, table detection, ball segmentation, ROI classification, number
assignment, JSON output, and debug image generation. All comments and function
documentation are in English so the file can be read independently from the
original multi-file project.
"""

# ---------------------------------------------------------------------------
# View classification helpers
# Source: split_images_by_view.py
# ---------------------------------------------------------------------------

import argparse
import contextlib
import io
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CATEGORIES = ("front", "side", "top_down")

RATIO_TRACKBAR_SCALE = 100
RATIO_TRACKBAR_MAX   = 400
EDGE_NAMES = ("top", "right", "bottom", "left")
EDITABLE_RATIO_VIEWS = ("front", "side")
GAIN_PARAM_SUFFIXES = ("depth_gain", "lateral_gain", "vertical_gain", "skew_gain")
LINE_SUPPORT_MIN_RATIO = 0.20
LINE_SUPPORT_MIN_COUNT = 3
RAY_OVERRIDE_MIN_EXTRA_RATIO = 0.10
RAY_OVERRIDE_MIN_EXTRA_COUNT = 2
RAY_OVERRIDE_MEAN_DIST_MARGIN = 0.35
BAND_GUARD_PX = 1.0
CONTOUR_QUAD_FILL_RATIO_MIN = 0.95
CONTOUR_REFINED_TO_GUIDE_AREA_RATIO_MAX = 1.12
STRIPED_EDGE_THRESHOLD = 0.32999944453299823
SOLID_EDGE_THRESHOLD = 0.022851233514670236

# A maioria das mesas do dataset tem felt azul, mas algumas usam verde ou
# roxo. Tentamos cada faixa de cor e mantemos a que isola a maior regiao
# contigua, assumindo que essa regiao corresponde ao pano da mesa.
FELT_HSV_RANGES = (
    (np.array([80, 35, 45]), np.array([112, 255, 255])),   # azul
    (np.array([35, 35, 45]), np.array([85, 255, 255])),    # verde
    (np.array([113, 35, 45]), np.array([150, 255, 255])),  # roxo
)


def build_felt_mask(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    kernel = np.ones((9, 9), np.uint8)

    best_mask = None
    best_area = -1
    for lower, upper in FELT_HSV_RANGES:
        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        contour = largest_contour(mask)
        area = cv2.contourArea(contour) if contour is not None else 0
        if area > best_area:
            best_area = area
            best_mask = mask
    return best_mask


def largest_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def long_side_angle(rect):
    (_, _), (width, height), angle = rect
    if width < height:
        angle += 90
    angle = abs(angle) % 180
    if angle > 90:
        angle = 180 - angle
    return angle


def line_orientation_ratios(mask, min_line_length):
    edges = cv2.Canny(mask, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=80,
        minLineLength=min_line_length,
        maxLineGap=30,
    )
    if lines is None:
        return 0.0, 0.0, 0.0

    angles = []
    for line in lines[:, 0]:
        x1, y1, x2, y2 = line
        dx = x2 - x1
        dy = y2 - y1
        length = (dx * dx + dy * dy) ** 0.5
        if length < min_line_length:
            continue

        angle = abs(np.degrees(np.arctan2(dy, dx)))
        if angle > 90:
            angle = 180 - angle
        angles.append(angle)

    if not angles:
        return 0.0, 0.0, 0.0

    angles = np.array(angles)
    horizontal = float(np.mean(angles < 12))
    vertical = float(np.mean(angles > 78))
    diagonal = float(np.mean((angles >= 12) & (angles <= 78)))
    return horizontal, vertical, diagonal


def extract_view_features_from_image(image):
    image_h, image_w = image.shape[:2]
    mask = build_felt_mask(image)
    contour = largest_contour(mask)
    if contour is None:
        return None

    contour_area = cv2.contourArea(contour)
    if contour_area <= 0:
        return None

    x, y, width, height = cv2.boundingRect(contour)
    rect = cv2.minAreaRect(contour)
    (_, _), (rect_w, rect_h), _ = rect
    long_side = max(rect_w, rect_h)
    short_side = min(rect_w, rect_h)

    moments = cv2.moments(contour)
    center_y = moments["m01"] / moments["m00"] if moments["m00"] else y + height / 2
    perimeter = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
    horizontal, vertical, diagonal = line_orientation_ratios(
        mask,
        min(image_w, image_h) // 8,
    )

    return {
        "area_ratio": contour_area / (image_w * image_h),
        "aspect_ratio": long_side / short_side if short_side else 0.0,
        "extent": contour_area / (width * height),
        "top": y / image_h,
        "bottom": (y + height) / image_h,
        "center_y": center_y / image_h,
        "angle": long_side_angle(rect),
        "approx_points": len(approx),
        "horizontal_lines": horizontal,
        "vertical_lines": vertical,
        "diagonal_lines": diagonal,
    }

def extract_view_features(image_path):
    """Load an image and extract viewpoint features from it."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")
    return extract_view_features_from_image(image)


def classify_view(features):
    if features is None:
        return "unknown"

    is_top_down_strong = (
        features["extent"] >= 0.85
        and features["horizontal_lines"] >= 0.70
        and features["diagonal_lines"] <= 0.15
    )
    is_top_down_compact = (
        features["extent"] >= 0.93
        and 1.75 <= features["aspect_ratio"] <= 2.25
        and features["horizontal_lines"] >= 0.65
        and features["diagonal_lines"] <= 0.08
        and features["approx_points"] <= 6
    )
    if is_top_down_strong or is_top_down_compact:
        return "top_down"

    is_side_by_shape = (
        features["area_ratio"] < 0.39
        and features["aspect_ratio"] >= 2.50
    )
    is_side_by_position = (
        features["area_ratio"] < 0.39
        and features["extent"] < 0.70
        and features["center_y"] > 0.52
    )
    is_side_by_diagonals = (
        features["area_ratio"] < 0.39
        and features["top"] > 0.18
        and features["diagonal_lines"] > 0.70
    )
    is_side_by_low_crop = (
        features["area_ratio"] < 0.20
        and features["center_y"] > 0.70
        and features["bottom"] > 0.88
        and features["extent"] < 0.72
    )
    if is_side_by_shape or is_side_by_position or is_side_by_diagonals or is_side_by_low_crop:
        return "side"

    return "front"


def classify_image_view(image):
    """Classify the viewpoint directly from an image array."""
    return classify_view(extract_view_features_from_image(image))


def classify_image_path(image_path):
    """Classify the viewpoint of an image stored on disk."""
    return classify_view(extract_view_features(image_path))


def collect_images(input_dir):
    """Collect supported image files from paths or folders."""
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def split_images(input_dir, output_dir, move=False):
    """Copy images into folders grouped by predicted viewpoint."""
    manifest = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "mode": "move" if move else "copy",
        "categories": {category: [] for category in CATEGORIES},
    }

    for image_path in collect_images(input_dir):
        view = classify_image_path(image_path)
        manifest["categories"].setdefault(view, [])
        category_dir = output_dir / view
        category_dir.mkdir(parents=True, exist_ok=True)

        destination = category_dir / image_path.name
        if move:
            shutil.move(str(image_path), str(destination))
        else:
            shutil.copy2(image_path, destination)

        manifest["categories"][view].append(image_path.name)

    return manifest


def write_manifest(manifest, output_dir):
    """Write a JSON manifest with view-classification results."""
    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest_path


def print_summary(manifest, manifest_path):
    """Print a short count summary for each viewpoint."""
    print(f"Saved manifest: {manifest_path}")
    for category, files in manifest["categories"].items():
        print(f"{category:<8}: {len(files)}")


def split_images_by_view_main():
    """Run the standalone view-splitting utility."""
    parser = argparse.ArgumentParser(
        description="Split pool-table images into top_down, front, and side folders."
    )
    parser.add_argument(
        "input_dir",
        nargs="x",
        default="development_set",
        help="Folder containing the images to split.",
    )
    parser.add_argument(
        "--output-dir",
        default="categorized_images",
        help="Folder where category subfolders and manifest.json will be created.",
    )
    parser.add_argument(
        "--move",
        action="store_true",
        help="Move files instead of copying them.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.is_dir():
        raise SystemExit(f"Input folder does not exist: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = split_images(input_dir, output_dir, move=args.move)
    manifest_path = write_manifest(manifest, output_dir)
    print_summary(manifest, manifest_path)




# ---------------------------------------------------------------------------
# Table geometry helpers
# Source: table.py
# ---------------------------------------------------------------------------

# ── Physical table constants (standard 9-ft pool table) ───────────────────────
# All measurements in mm. Adjust if you're shooting a different table size.
TABLE_REAL = {
    "long":  {"carpet": 2540, "total": 2946},   # playing surface / outer frame
    "short": {"carpet": 1270, "total": 1676},
}
BORDER_MM = 0.5 * (TABLE_REAL["long"]["total"] - TABLE_REAL["long"]["carpet"])

# Hardcoded border-ratio presets you can tune by hand.
# Values are relative to the mean projected rail thickness estimated from the
# carpet quad for the current image.
#
# Edge order:
#   0 = top    (TL -> TR)
#   1 = right  (TR -> BR)
#   2 = bottom (BR -> BL)
#   3 = left   (BL -> TL)
#
# For each edge, the tuple is (start_ratio, end_ratio).
# The side profile assumes the closer lateral rail is on the LEFT; if the
# closer rail is on the right, the code mirrors the profile automatically.
BORDER_RATIO_PRESETS = {
    "top_down": [ # This must stay fixed
        (1.00, 1.00),
        (1.00, 1.00),
        (1.00, 1.00),
        (1.00, 1.00),
    ],
    "front": [
        (0.20, 0.20),
        (0.70, 1.00),
        (1.55, 1.55),
        (1.00, 0.70),
    ],
    "side": [
        (0.80, 0.62),
        (0.30, 0.50),
        (1.45, 1.95),
        (1.00, 0.62),
    ],
}


def ratio_param_key(view, edge_name, endpoint):
    return f"{view}_{edge_name}_{endpoint}"


def ratio_defaults_from_presets():
    defaults = {}
    for view in EDITABLE_RATIO_VIEWS:
        for edge_name, (start_ratio, end_ratio) in zip(EDGE_NAMES, BORDER_RATIO_PRESETS[view]):
            defaults[ratio_param_key(view, edge_name, "start")] = int(round(start_ratio * RATIO_TRACKBAR_SCALE))
            defaults[ratio_param_key(view, edge_name, "end")] = int(round(end_ratio * RATIO_TRACKBAR_SCALE))
    return defaults


# ── tuneable defaults ──────────────────────────────────────────────────────────
# `DEFAULTS` is the single source of truth for the detector parameters used by
# `detect_table()`. Any caller can still override individual values by passing a
# params dict, but there is no second per-view config block elsewhere in this
# file anymore.
DEFAULTS = {
    # Carpet quad parameters.
    "felt_lower_h": 98,
    "felt_lower_s": 105,
    "felt_lower_v": 110,
    "felt_upper_h": 138,
    "felt_upper_s": 236,
    "felt_upper_v": 245,
    "felt_close_kernel": 15,
    "felt_open_kernel": 11,
    "contour_area_min_pct": 5.39,
    "contour_area_max_pct": 68.15,
    "contour_solidity_min": 71.27,
    "contour_center_margin_pct": 29.52,
    "contour_poly_epsilon_pct": 2.5,

    # Table quad parameters.
    "border_expand": 122,
    "min_scan_scale": 20,   # x 0.01 -> 0.20
    "max_scan_scale": 84,   # x 0.01 -> 0.84
    "n_samples": 200,
    "inlier_thresh": 10.37,

    # Table quad border-ratio parameters.
    **ratio_defaults_from_presets(),
    "front_top_start": 49,
    "front_top_end": 54,
    "front_right_start": 90,
    "front_right_end": 134,
    "front_bottom_start": 167,
    "front_bottom_end": 84,
    "front_left_start": 203,
    "front_left_end": 167,
    "side_top_start": 64,
    "side_top_end": 22,
    "side_right_start": 110,
    "side_right_end": 222,
    "side_bottom_start": 206,
    "side_bottom_end": 275,
    "side_left_start": 237,
    "side_left_end": 9,
    "front_depth_gain": -115,
    "front_lateral_gain": 30,
    "front_vertical_gain": -22,
    "front_skew_gain": 81,
    "side_depth_gain": -29,
    "side_lateral_gain": -120,
    "side_vertical_gain": 93,
    "side_skew_gain": 2,
}

def normalize_detect_table_params(params=None):
    normalized = DEFAULTS.copy()
    if params:
        normalized.update(params)
    return normalized


def table_params_for_view(view, overrides=None):
    """Backward-compatible helper that starts from `DEFAULTS`."""
    params = normalize_detect_table_params(overrides)
    if view is not None:
        params["view"] = view
    return params


def table_params_for_image(image, overrides=None):
    """Return `DEFAULTS` plus optional overrides, with resolved view attached."""
    view = overrides.get("view") if overrides is not None else None
    if view in (None, "unknown", "custom"):
        view = classify_image_view(image)
    return table_params_for_view(view, overrides=overrides)


# ══════════════════════════════════════════════════════════════════════════════
# RANSAC line fitter
# ══════════════════════════════════════════════════════════════════════════════
def intersect_infinite_lines(p1, d1, p2, d2):
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 1e-10:
        return None
    diff = p2 - p1
    t = (diff[0] * d2[1] - diff[1] * d2[0]) / cross
    return p1 + t * d1


def line_from_edge_offsets(p1, p2, normal, start_offset, end_offset):
    start_pt = p1 + normal * float(start_offset)
    end_pt = p2 + normal * float(end_offset)
    direction = end_pt - start_pt
    length = np.linalg.norm(direction)
    if length < 1e-6:
        return None
    return start_pt, direction / length


def clamp_offsets_to_band(start_offset, end_offset, scan_range, scan_limit):
    start_low = float(scan_range[0])
    start_high = float(scan_limit[0])
    end_low = float(scan_range[1])
    end_high = float(scan_limit[1])

    if start_high - start_low > 2.0 * BAND_GUARD_PX:
        start_low += BAND_GUARD_PX
        start_high -= BAND_GUARD_PX
    if end_high - end_low > 2.0 * BAND_GUARD_PX:
        end_low += BAND_GUARD_PX
        end_high -= BAND_GUARD_PX

    return (
        float(np.clip(start_offset, start_low, start_high)),
        float(np.clip(end_offset,   end_low, end_high)),
    )


def line_offsets_against_edge(line, carpet_p1, carpet_p2, normal):
    if line is None:
        return None

    anchor, direction = line
    hit_start = intersect_infinite_lines(anchor, direction, carpet_p1, normal)
    hit_end = intersect_infinite_lines(anchor, direction, carpet_p2, normal)
    if hit_start is None or hit_end is None:
        return None

    return (
        float(np.dot(hit_start - carpet_p1, normal)),
        float(np.dot(hit_end   - carpet_p2, normal)),
    )


def constrain_line_to_scan_band(line, carpet_p1, carpet_p2, normal, scan_range, scan_limit):
    offsets = line_offsets_against_edge(line, carpet_p1, carpet_p2, normal)
    if offsets is None:
        return None, None

    start_offset, end_offset = clamp_offsets_to_band(
        offsets[0],
        offsets[1],
        scan_range,
        scan_limit,
    )
    constrained = line_from_edge_offsets(
        carpet_p1,
        carpet_p2,
        normal,
        start_offset,
        end_offset,
    )
    return constrained, (start_offset, end_offset)


def evaluate_line_support(transition_pts, line, inlier_thresh):
    total = len(transition_pts)
    if line is None or total == 0:
        return {
            "count": 0,
            "total": total,
            "ratio": 0.0,
            "mean_dist": float("inf"),
        }

    pts = np.array(transition_pts, dtype=np.float64)
    anchor, direction = line
    length = np.linalg.norm(direction)
    if length < 1e-6:
        return {
            "count": 0,
            "total": total,
            "ratio": 0.0,
            "mean_dist": float("inf"),
        }

    direction = direction / length
    normal = np.array([-direction[1], direction[0]])
    dists = np.abs((pts - anchor) @ normal)
    inlier_mask = dists <= inlier_thresh
    inlier_count = int(np.sum(inlier_mask))
    if inlier_count > 0:
        mean_dist = float(np.mean(dists[inlier_mask]))
    else:
        mean_dist = float(np.mean(dists))

    return {
        "count": inlier_count,
        "total": total,
        "ratio": inlier_count / total,
        "mean_dist": mean_dist,
    }


def required_line_support(total_hits):
    if total_hits < 2:
        return 2
    return min(
        total_hits,
        max(LINE_SUPPORT_MIN_COUNT, int(np.ceil(total_hits * LINE_SUPPORT_MIN_RATIO))),
    )


def should_prefer_ray_candidate(ray_support, parallel_support, edge_name=None):

    total = max(ray_support["total"], parallel_support["total"], 1)
    count_delta = ray_support["count"] - parallel_support["count"]
    ratio_delta = ray_support["ratio"] - parallel_support["ratio"]
    mean_dist_delta = parallel_support["mean_dist"] - ray_support["mean_dist"]

    # If the ray-aligned line is clearly cleaner and has at least comparable
    # support, prefer it over the artificial carpet-parallel fallback.
    if (
        count_delta >= 0
        and ratio_delta >= 0.03
        and mean_dist_delta >= 1.0
    ):
        return True

    if ray_support["count"] > parallel_support["count"]:
        extra_needed = max(
            1,
            min(
                RAY_OVERRIDE_MIN_EXTRA_COUNT,
                int(np.ceil(total * RAY_OVERRIDE_MIN_EXTRA_RATIO)),
            ),
        )
        if ray_support["count"] >= parallel_support["count"] + extra_needed:
            return True

    if ray_support["count"] == parallel_support["count"]:
        if ray_support["mean_dist"] + RAY_OVERRIDE_MEAN_DIST_MARGIN < parallel_support["mean_dist"]:
            return True

    # Even without a large inlier-count gap, a much tighter ray fit should win.
    if count_delta >= 0 and mean_dist_delta >= 2.0:
        return True

    return False


def fit_line_with_fallback(
    transition_pts,
    carpet_p1,
    carpet_p2,
    normal,
    scan_range,
    scan_limit,
    inlier_thresh=8.0,
    edge_name=None,
):
    total_hits = len(transition_pts)
    needed_support = required_line_support(total_hits)
    mid_start = 0.5 * (scan_range[0] + scan_limit[0])
    mid_end = 0.5 * (scan_range[1] + scan_limit[1])
    shared_low = max(scan_range[0], scan_range[1])
    shared_high = min(scan_limit[0], scan_limit[1])

    parallel_line = None
    parallel_offsets = None
    if shared_low <= shared_high:
        middle_offset = float(np.clip(0.5 * (mid_start + mid_end), shared_low, shared_high))
        parallel_line = line_from_edge_offsets(
            carpet_p1,
            carpet_p2,
            normal,
            middle_offset,
            middle_offset,
        )
        parallel_offsets = (middle_offset, middle_offset)

    parallel_support = evaluate_line_support(transition_pts, parallel_line, inlier_thresh)

    pts = np.array(transition_pts, dtype=np.float64)
    ray_line = fit_line_from_hits_ransac(transition_pts, inlier_thresh=inlier_thresh) if len(pts) >= 2 else None
    constrained_line = None
    constrained_offsets = None
    if ray_line is not None:
        constrained_line, constrained_offsets = constrain_line_to_scan_band(
            ray_line,
            carpet_p1,
            carpet_p2,
            normal,
            scan_range,
            scan_limit,
        )
    ray_support = evaluate_line_support(transition_pts, constrained_line, inlier_thresh)

    parallel_ok = parallel_line is not None and parallel_support["count"] >= needed_support
    ray_ok = constrained_line is not None and ray_support["count"] >= needed_support

    debug = {
        "needed": needed_support,
        "parallel": parallel_support,
        "rays": ray_support,
    }

    if parallel_ok and ray_ok:
        if should_prefer_ray_candidate(ray_support, parallel_support, edge_name=edge_name):
            debug["chosen"] = ray_support
            return constrained_line, "rays", constrained_offsets, debug
        debug["chosen"] = parallel_support
        return parallel_line, "parallel", parallel_offsets, debug

    if parallel_ok:
        debug["chosen"] = parallel_support
        return parallel_line, "parallel", parallel_offsets, debug

    if ray_ok:
        debug["chosen"] = ray_support
        return constrained_line, "rays", constrained_offsets, debug

    return None, "none", None, debug


def constrain_quad_to_scan_band(candidate_quad, debug_edges):
    if candidate_quad is None or len(debug_edges) != 4:
        return None

    pts = np.array(candidate_quad, dtype=np.float64).reshape(4, 2)
    constrained_lines = []

    for i, edge_info in enumerate(debug_edges):
        # Corner order is [top-right, bottom-right, bottom-left, top-left].
        # Edge i therefore runs from corner (i-1) to corner i.
        edge_start = pts[(i - 1) % 4]
        edge_end = pts[i]
        edge_vec = edge_end - edge_start
        edge_len = np.linalg.norm(edge_vec)
        candidate_line = None
        if edge_len >= 1e-6:
            candidate_line = (edge_start, edge_vec / edge_len)

        constrained_line, _ = constrain_line_to_scan_band(
            candidate_line,
            edge_info["p1"],
            edge_info["p2"],
            edge_info["normal"],
            edge_info["scan_range"],
            edge_info["scan_limit"],
        )
        if constrained_line is None:
            constrained_line = edge_info.get("fitted_line")
        if constrained_line is None:
            return None
        constrained_lines.append(constrained_line)

    new_pts = []
    for i in range(4):
        p1, d1 = constrained_lines[i]
        p2, d2 = constrained_lines[(i + 1) % 4]
        pt = intersect_infinite_lines(p1, d1, p2, d2)
        if pt is None:
            return None
        new_pts.append(pt)

    return np.array(new_pts, dtype=np.int32).reshape(-1, 1, 2)


def resolve_view(image, params=None):
    view = params.get("view") if params is not None else None
    if view in (None, "unknown", "custom"):
        view = classify_image_view(image)
    return view


def quad_edge_lengths(pts):
    return (
        np.linalg.norm(pts[1] - pts[0]),
        np.linalg.norm(pts[2] - pts[1]),
        np.linalg.norm(pts[2] - pts[3]),
        np.linalg.norm(pts[3] - pts[0]),
    )


# ══════════════════════════════════════════════════════════════════════════════
# Core detection
# ══════════════════════════════════════════════════════════════════════════════

def expand_polygon(approx, expand_px):
    pts      = approx.reshape(-1, 2).astype(np.float64)
    n        = len(pts)
    centroid = pts.mean(axis=0)

    offset_edges = []
    for i in range(n):
        p1 = pts[i];  p2 = pts[(i + 1) % n]
        edge   = p2 - p1
        length = np.linalg.norm(edge)
        if length == 0:
            continue
        edge_dir = edge / length
        normal   = np.array([-edge_dir[1], edge_dir[0]])
        mid      = (p1 + p2) / 2
        if np.dot(normal, mid - centroid) < 0:
            normal = -normal
        offset_edges.append((p1 + normal * expand_px, edge_dir))

    def line_intersect(p1, d1, p2, d2):
        cross = d1[0]*d2[1] - d1[1]*d2[0]
        if abs(cross) < 1e-10:
            return None
        diff = p2 - p1
        t    = (diff[0]*d2[1] - diff[1]*d2[0]) / cross
        return p1 + t * d1

    new_pts = []
    for i in range(len(offset_edges)):
        p1, d1 = offset_edges[i]
        p2, d2 = offset_edges[(i + 1) % len(offset_edges)]
        pt = line_intersect(p1, d1, p2, d2)
        if pt is not None:
            new_pts.append(pt)

    return np.array(new_pts, dtype=np.int32).reshape(-1, 1, 2)


def point_line_distance(point, line_p1, line_p2):
    edge = line_p2 - line_p1
    length = np.linalg.norm(edge)
    if length < 1e-6:
        return 0.0
    normal = np.array([-edge[1], edge[0]], dtype=np.float64) / length
    return float(abs(np.dot(point - line_p1, normal)))


def project_outer_table_quad_from_carpet(approx_carpet):
    carpet_quad = order_points(approx_carpet.reshape(4, 2)).astype(np.float32)

    carpet_rect = np.array([
        [0.0, 0.0],
        [TABLE_REAL["long"]["carpet"], 0.0],
        [TABLE_REAL["long"]["carpet"], TABLE_REAL["short"]["carpet"]],
        [0.0, TABLE_REAL["short"]["carpet"]],
    ], dtype=np.float32)
    outer_rect = np.array([
        [-BORDER_MM, -BORDER_MM],
        [TABLE_REAL["long"]["carpet"] + BORDER_MM, -BORDER_MM],
        [TABLE_REAL["long"]["carpet"] + BORDER_MM, TABLE_REAL["short"]["carpet"] + BORDER_MM],
        [-BORDER_MM, TABLE_REAL["short"]["carpet"] + BORDER_MM],
    ], dtype=np.float32)

    homography = cv2.getPerspectiveTransform(carpet_rect, carpet_quad)
    outer_quad = cv2.perspectiveTransform(outer_rect.reshape(1, -1, 2), homography)[0]
    return carpet_quad.astype(np.float64), outer_quad.astype(np.float64)


def mirror_ratio_profile(profile):
    return [
        tuple(reversed(profile[0])),
        tuple(reversed(profile[3])),
        tuple(reversed(profile[2])),
        tuple(reversed(profile[1])),
    ]


def carpet_perspective_features(approx_carpet):
    pts = order_points(approx_carpet.reshape(4, 2)).astype(np.float64)
    top_len, right_len, bottom_len, left_len = quad_edge_lengths(pts)
    top_mid = 0.5 * (pts[0] + pts[1])
    bottom_mid = 0.5 * (pts[3] + pts[2])
    centroid = pts.mean(axis=0)

    mean_h = max(1.0, 0.5 * (top_len + bottom_len))
    side_sum = max(1.0, left_len + right_len)
    depth_sum = max(1.0, top_len + bottom_len)
    image_h = max(1.0, float(np.max(pts[:, 1]) - np.min(pts[:, 1])))

    return {
        "depth_strength": float((bottom_len - top_len) / depth_sum),
        "lateral_strength": float((left_len - right_len) / side_sum),
        "vertical_position": float((centroid[1] - np.min(pts[:, 1])) / image_h),
        "skew_strength": float((bottom_mid[0] - top_mid[0]) / mean_h),
        "right_len": float(right_len),
        "left_len": float(left_len),
    }


def ratio_profile_for_view(view, approx_carpet, params=None):
    base_profile = BORDER_RATIO_PRESETS.get(view, BORDER_RATIO_PRESETS["front"])
    profile = []

    for edge_name, edge_ratios in zip(EDGE_NAMES, base_profile):
        if params is not None and view in EDITABLE_RATIO_VIEWS:
            start_ratio = params[ratio_param_key(view, edge_name, "start")] / RATIO_TRACKBAR_SCALE
            end_ratio = params[ratio_param_key(view, edge_name, "end")] / RATIO_TRACKBAR_SCALE
            profile.append((start_ratio, end_ratio))
        else:
            profile.append(tuple(edge_ratios))

    if view not in EDITABLE_RATIO_VIEWS or params is None:
        return profile

    features = carpet_perspective_features(approx_carpet)
    if view == "side" and features["right_len"] > features["left_len"]:
        profile = mirror_ratio_profile(profile)
        features["lateral_strength"] *= -1.0
        features["skew_strength"] *= -1.0

    depth_gain = params.get(f"{view}_depth_gain", DEFAULTS[f"{view}_depth_gain"]) / RATIO_TRACKBAR_SCALE
    lateral_gain = params.get(f"{view}_lateral_gain", DEFAULTS[f"{view}_lateral_gain"]) / RATIO_TRACKBAR_SCALE
    vertical_gain = params.get(f"{view}_vertical_gain", DEFAULTS[f"{view}_vertical_gain"]) / RATIO_TRACKBAR_SCALE
    skew_gain = params.get(f"{view}_skew_gain", DEFAULTS[f"{view}_skew_gain"]) / RATIO_TRACKBAR_SCALE

    depth_feature = features["depth_strength"]
    lateral_feature = features["lateral_strength"]
    vertical_feature = features["vertical_position"] - 0.5
    skew_feature = features["skew_strength"]

    endpoint_signs = (
        (-1.0, 1.0),
        (1.0, 1.0),
        (1.0, -1.0),
        (-1.0, -1.0),
    )
    depth_edge_signs = (
        (1.0, 1.0),
        (0.0, 0.0),
        (-1.0, -1.0),
        (0.0, 0.0),
    )

    adjusted_profile = []
    for edge_idx, (start_ratio, end_ratio) in enumerate(profile):
        start_sign, end_sign = endpoint_signs[edge_idx]
        depth_start, depth_end = depth_edge_signs[edge_idx]
        start_ratio += depth_gain * depth_feature * depth_start
        end_ratio += depth_gain * depth_feature * depth_end
        start_ratio += lateral_gain * lateral_feature * start_sign
        end_ratio += lateral_gain * lateral_feature * end_sign
        start_ratio += vertical_gain * vertical_feature
        end_ratio += vertical_gain * vertical_feature
        start_ratio += skew_gain * skew_feature * start_sign
        end_ratio += skew_gain * skew_feature * end_sign
        adjusted_profile.append((
            max(0.05, float(start_ratio)),
            max(0.05, float(end_ratio)),
        ))

    return adjusted_profile


def estimate_border_px_per_edge(approx_carpet, view, params=None):
    carpet_quad, outer_quad = project_outer_table_quad_from_carpet(approx_carpet)

    planar_ranges = []
    for i in range(4):
        carpet_p1 = carpet_quad[i]
        carpet_p2 = carpet_quad[(i + 1) % 4]
        outer_p1 = outer_quad[i]
        outer_p2 = outer_quad[(i + 1) % 4]
        planar_ranges.append((
            max(4.0, point_line_distance(carpet_p1, outer_p1, outer_p2)),
            max(4.0, point_line_distance(carpet_p2, outer_p1, outer_p2)),
        ))

    base_border_px = max(4.0, float(np.mean(planar_ranges)))
    ratio_profile = ratio_profile_for_view(view, approx_carpet, params)

    predicted_ranges = []
    for start_ratio, end_ratio in ratio_profile:
        predicted_ranges.append((
            max(4.0, base_border_px * float(start_ratio)),
            max(4.0, base_border_px * float(end_ratio)),
        ))

    return predicted_ranges, predicted_ranges

def fit_line_from_hits_ransac(transition_pts, n_iter=500, inlier_thresh=4.0):
    pts = np.array(transition_pts, dtype=np.float64)
    n = len(pts)
    if n < 2:
        return None

    # Make the scan fit deterministic for the same hit set so the returned
    # warp quad does not drift between runs.
    seed_basis = int(np.sum(np.round(pts * 100.0)))
    rng = np.random.default_rng(seed_basis & 0xFFFFFFFF)

    best_line = None
    best_count = 0

    for _ in range(n_iter):
        i, j = rng.choice(n, 2, replace=False)
        p1, p2 = pts[i], pts[j]
        d = p2 - p1
        length = np.linalg.norm(d)
        if length < 1e-6: continue
        d /= length
        normal = np.array([-d[1], d[0]])

        dists = np.abs((pts - p1) @ normal)
        mask = dists < inlier_thresh
        inliers = np.sum(mask)

        if inliers > best_count:
            best_count = inliers
            inlier_pts = pts[mask]
            mean = inlier_pts.mean(axis=0)
            _, _, vt = np.linalg.svd(inlier_pts - mean)
            best_line = (mean, vt[0])

    if best_count < 2:
        return None
        
    return best_line

def detect_table_edges(image, approx_carpet,
                       view="unknown",
                       params=None,
                       n_samples=20,
                       inlier_thresh_px=4,
                       min_scan_scale=0.3,
                       max_scan_scale=1.8,
                       min_scan_px=None,
                       max_scan_px=None):
    
    hsv          = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h_img, w_img = image.shape[:2]
    pts          = approx_carpet.reshape(-1, 2).astype(np.float64)
    n            = len(pts)
    centroid     = pts.mean(axis=0)

    min_border_px_per_edge, max_border_px_per_edge = estimate_border_px_per_edge(approx_carpet, view, params)
    def outward_normal(p1, p2):
        edge     = p2 - p1
        length   = np.linalg.norm(edge)
        if length == 0:
            return np.array([0.0, 0.0])
        edge_dir = edge / length
        normal   = np.array([-edge_dir[1], edge_dir[0]])
        mid      = (p1 + p2) / 2
        if np.dot(normal, mid - centroid) < 0:
            normal = -normal
        return normal

    def is_table_zone(px, py):
        if px < 0 or py < 0 or px >= w_img or py >= h_img:
            return False
        h_val, s_val, v_val = hsv[py, px]
        if 95 <= h_val <= 125 and s_val >= 100 and v_val >= 40:
            return True
        if s_val < 80 and 30 <= v_val <= 180:
            return True
        return False

    def line_intersect(p1, d1, p2, d2):
        cross = d1[0]*d2[1] - d1[1]*d2[0]
        if abs(cross) < 1e-10:
            return None
        diff = p2 - p1
        t    = (diff[0]*d2[1] - diff[1]*d2[0]) / cross
        return p1 + t * d1

    fitted_lines = []
    debug_edges  = []

    for i in range(n):
        p1         = pts[i]
        p2         = pts[(i + 1) % n]
        normal     = outward_normal(p1, p2)

        min_border_start, min_border_end = min_border_px_per_edge[i]
        max_border_start, max_border_end = max_border_px_per_edge[i]

        transition_pts = []
        edge_rays      = []

        for j in range(n_samples):
            t      = j / max(n_samples - 1, 1)
            sample = p1 + t * (p2 - p1)
            hit    = None
            min_border_est = (1.0 - t) * min_border_start + t * min_border_end
            max_border_est = (1.0 - t) * max_border_start + t * max_border_end
            edge_min_scan = int(min_scan_px) if min_scan_px is not None \
                            else max(2, int(min_border_est * min_scan_scale))
            edge_max_scan = int(max_scan_px) if max_scan_px is not None \
                            else max(edge_min_scan + 5, int(max_border_est * max_scan_scale))

            for step in range(1, edge_max_scan + 1):
                probe  = sample + normal * step
                px, py = int(round(probe[0])), int(round(probe[1]))
                if not is_table_zone(px, py):
                    if step > edge_min_scan:
                        hit = probe - normal
                    break

            edge_rays.append((sample, hit))
            if hit is not None:
                transition_pts.append(hit)

        scan_range = (
            (max(2, int(min_border_start * min_scan_scale)), max(2, int(min_border_end * min_scan_scale)))
            if min_scan_px is None else (int(min_scan_px), int(min_scan_px))
        )
        scan_limit = (
            (
                max(
                    max(2, int(min_border_start * min_scan_scale)) + 5,
                    int(max_border_start * max_scan_scale),
                ),
                max(
                    max(2, int(min_border_end * min_scan_scale)) + 5,
                    int(max_border_end * max_scan_scale),
                ),
            )
            if max_scan_px is None else (int(max_scan_px), int(max_scan_px))
        )

        debug_edges.append({
            "p1": p1.copy(),
            "p2": p2.copy(),
            "normal": normal.copy(),
            "rays": edge_rays,
            "min_range": (float(min_border_start), float(min_border_end)),
            "max_range": (float(max_border_start), float(max_border_end)),
            "scan_range": scan_range,
            "scan_limit": scan_limit,
        })
        
        line, fit_mode, fitted_offsets, fit_debug = fit_line_with_fallback(
            transition_pts,
            carpet_p1=p1,
            carpet_p2=p2,
            normal=normal,
            scan_range=scan_range,
            scan_limit=scan_limit,
            inlier_thresh=inlier_thresh_px,
            edge_name=EDGE_NAMES[i] if i < len(EDGE_NAMES) else str(i),
        )
        debug_edges[-1]["fit_mode"] = fit_mode
        debug_edges[-1]["fitted_offsets"] = fitted_offsets
        debug_edges[-1]["fit_debug"] = fit_debug
        fitted_lines.append(line)

    if any(fl is None for fl in fitted_lines):
        return None, debug_edges

    new_pts = []
    for i in range(4):
        p1, d1 = fitted_lines[i]
        p2, d2 = fitted_lines[(i + 1) % 4]
        pt = line_intersect(p1, d1, p2, d2)
        if pt is None:
            return None, debug_edges
        new_pts.append(pt)

    for edge_info, line in zip(debug_edges, fitted_lines):
        if line is not None:
            anchor, direction = line
            edge_info["fitted_line"] = (anchor.copy(), direction.copy())
        else:
            edge_info["fitted_line"] = None

    return np.array(new_pts, dtype=np.int32).reshape(-1, 1, 2), debug_edges

def odd_kernel_size(value, minimum=1):
    value = int(round(value))
    value = max(minimum, value)
    if value % 2 == 0:
        value += 1
    return value


def find_table_contour(contours, image_shape, params=None):
    h, w = image_shape[:2]
    image_area = h * w
    candidates = []
    params = params or DEFAULTS
    area_min_ratio = params.get("contour_area_min_pct", DEFAULTS["contour_area_min_pct"]) / 100.0
    area_max_ratio = params.get("contour_area_max_pct", DEFAULTS["contour_area_max_pct"]) / 100.0
    solidity_min = params.get("contour_solidity_min", DEFAULTS["contour_solidity_min"]) / 100.0
    center_margin_ratio = params.get("contour_center_margin_pct", DEFAULTS["contour_center_margin_pct"]) / 100.0

    for c in contours:
        area = cv2.contourArea(c)
        
        # Table should be a significant portion of the image
        if area < image_area * area_min_ratio or area > image_area * area_max_ratio:
            continue

        # Convexity check — table should be roughly convex
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            continue
        solidity = area / hull_area
        if solidity < solidity_min:  # noisy/irregular contours will fail this
            continue

        # Should be roughly centered in the image
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
        if cx < w * center_margin_ratio or cx > w * (1.0 - center_margin_ratio):
            continue

        candidates.append((area, c))

    if not candidates:
        return None

    # Largest passing candidate is the table
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]

def contour_to_quad(contour, params=None):
    # Get the convex hull and ONLY use these points for grouping and fitting.
    # This acts like a rubber band, completely ignoring the inward dips of the pockets.
    hull = cv2.convexHull(contour)
    hull_pts = hull.reshape(-1, 2).astype(np.float32)
    contour_area = cv2.contourArea(contour)

    peri = cv2.arcLength(hull, True)
    params = params or DEFAULTS
    epsilon_ratio = params.get("contour_poly_epsilon_pct", DEFAULTS["contour_poly_epsilon_pct"]) / 100.0
    approx = cv2.approxPolyDP(hull, epsilon_ratio * peri, True)

    if len(approx) == 4:
        guide = order_points(approx.reshape(4, 2)).astype(np.float32)
    else:
        rect = cv2.minAreaRect(hull)
        guide = order_points(cv2.boxPoints(rect)).astype(np.float32)

    # Group ONLY the outer hull points to their closest guide segment
    sides = [[], [], [], []]
    for p in hull_pts:
        min_dist = float('inf')
        best_side = 0
        for i in range(4):
            p1 = guide[i]
            p2 = guide[(i + 1) % 4]
            
            line_vec = p2 - p1
            line_len = np.linalg.norm(line_vec)
            if line_len < 1e-6: continue

            line_dir = line_vec / line_len
            v = p - p1
            t = np.dot(v, line_dir)
            t = max(0, min(line_len, t)) 
            closest_pt = p1 + t * line_dir
            dist = np.linalg.norm(p - closest_pt)

            if dist < min_dist:
                min_dist = dist
                best_side = i

        sides[best_side].append(p)

    lines = []
    for s in sides:
        # Standard L2 distance is fine now because the hull naturally excludes inner outliers
        if len(s) >= 2: 
            vx, vy, x0, y0 = cv2.fitLine(np.array(s), cv2.DIST_L2, 0, 0.01, 0.01)
            lines.append((np.array([x0[0], y0[0]]), np.array([vx[0], vy[0]])))

    if len(lines) != 4:
        return np.int32(guide).reshape(-1, 1, 2)

    # Intersect the 4 clean boundary lines to get sharp corners
    corners = []
    for i in range(4):
        p1, d1 = lines[i]
        p2, d2 = lines[(i + 1) % 4]

        cross = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(cross) < 1e-8:
            return np.int32(guide).reshape(-1, 1, 2)

        diff = p2 - p1
        t = (diff[0] * d2[1] - diff[1] * d2[0]) / cross
        corners.append(p1 + t * d1)

    refined_quad = order_points(np.array(corners, dtype=np.float32)).astype(np.float32)
    guide_area = cv2.contourArea(guide.astype(np.int32))
    refined_area = cv2.contourArea(refined_quad.astype(np.int32))
    if refined_area <= 1.0:
        return np.int32(guide).reshape(-1, 1, 2)

    contour_fill_ratio = float(contour_area / refined_area)
    refined_to_guide_area_ratio = (
        float(refined_area / guide_area) if guide_area > 1.0 else 1.0
    )
    # When the line-refined quad expands far beyond the felt contour, it tends
    # to create the low-score failure cases on hard perspective views. In those
    # cases, the direct 4-corner hull approximation is usually more faithful.
    if len(approx) == 4 and (
        contour_fill_ratio < CONTOUR_QUAD_FILL_RATIO_MIN
        or refined_to_guide_area_ratio > CONTOUR_REFINED_TO_GUIDE_AREA_RATIO_MAX
    ):
        return np.int32(guide).reshape(-1, 1, 2)

    return np.int32(refined_quad).reshape(-1, 1, 2)


def detect_carpet_quad(image, params=None):
    params = normalize_detect_table_params(params)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_blue = np.array([
        params.get("felt_lower_h", DEFAULTS["felt_lower_h"]),
        params.get("felt_lower_s", DEFAULTS["felt_lower_s"]),
        params.get("felt_lower_v", DEFAULTS["felt_lower_v"]),
    ])
    upper_blue = np.array([
        params.get("felt_upper_h", DEFAULTS["felt_upper_h"]),
        params.get("felt_upper_s", DEFAULTS["felt_upper_s"]),
        params.get("felt_upper_v", DEFAULTS["felt_upper_v"]),
    ])
    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    kernel_close = np.ones(
        (
            odd_kernel_size(params.get("felt_close_kernel", DEFAULTS["felt_close_kernel"])),
            odd_kernel_size(params.get("felt_close_kernel", DEFAULTS["felt_close_kernel"])),
        ),
        np.uint8,
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

    kernel_open = np.ones(
        (
            odd_kernel_size(params.get("felt_open_kernel", DEFAULTS["felt_open_kernel"])),
            odd_kernel_size(params.get("felt_open_kernel", DEFAULTS["felt_open_kernel"])),
        ),
        np.uint8,
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    preflood_mask = mask.copy()

    h, w = mask.shape[:2]
    flood = mask.copy()
    border_mask = np.zeros((h + 2, w + 2), np.uint8)
    for x in range(w):
        if flood[0, x] == 255:
            cv2.floodFill(flood, border_mask, (x, 0), 0)
        if flood[h - 1, x] == 255:
            cv2.floodFill(flood, border_mask, (x, h - 1), 0)
    for y in range(h):
        if flood[y, 0] == 255:
            cv2.floodFill(flood, border_mask, (0, y), 0)
        if flood[y, w - 1] == 255:
            cv2.floodFill(flood, border_mask, (w - 1, y), 0)
    mask = flood

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    table_contour = find_table_contour(contours, image.shape, params=params)
    if table_contour is None:
        fallback_mask = preflood_mask.copy()
        fallback_contours, _ = cv2.findContours(fallback_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fallback_contour = find_table_contour(fallback_contours, image.shape, params=params)
        if fallback_contour is not None:
            mask = fallback_mask
            table_contour = fallback_contour
        else:
            broad_mask = build_felt_mask(image)
            broad_contours, _ = cv2.findContours(broad_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            broad_contour = find_table_contour(broad_contours, image.shape, params=params)
            if broad_contour is not None:
                mask = broad_mask
                table_contour = broad_contour

    if table_contour is None:
        return None, None

    quad = contour_to_quad(table_contour, params=params)
    quad_ordered = order_points(quad.reshape(-1, 2)).astype(np.int32)
    return quad_ordered, mask

def detect_table(image, params=None):
    params = normalize_detect_table_params(params)
    view = resolve_view(image, params)
    quad_ordered, mask = detect_carpet_quad(image, params)
    if quad_ordered is None:
        return None, None, None, None
    

    scan_quad, debug_rays = detect_table_edges(
        image, quad_ordered,
        view             = view,
        params           = params,
        n_samples        = params.get("n_samples", DEFAULTS["n_samples"]),
        inlier_thresh_px = params.get("inlier_thresh", DEFAULTS["inlier_thresh"]),
        min_scan_scale   = params.get("min_scan_scale", DEFAULTS["min_scan_scale"]) / 100.0,
        max_scan_scale   = params.get("max_scan_scale", DEFAULTS["max_scan_scale"]) / 100.0,
    )

    if scan_quad is not None and view=="front":
        return scan_quad, quad_ordered, mask, debug_rays
    # Ajuste final por tipo de vista. O scan por cor encontra bem o pano e
    # muitas bordas, mas a parte preta da mesa confunde-se com fundo/sombras.
    # O modelo geometrico usa o pano como ancora e expande de forma diferente
    # para top_down, front e side.
    model_quad = estimate_table_quad_by_view(
        image,
        quad_ordered,
        view,
        scan_quad=scan_quad,
    )

    if model_quad is not None:
        model_quad = constrain_quad_to_scan_band(model_quad, debug_rays)

    if model_quad is None:
        model_quad = scan_quad

    if model_quad is None:
        model_quad = expand_polygon(
            quad_ordered,
            params.get("border_expand", DEFAULTS["border_expand"]),
        )

    final_quad = model_quad
    if scan_quad is not None:
        if view == "top_down":
            final_quad = scan_quad
        elif view == "side":
            weak_scan_edge = any(edge.get("fit_mode") == "none" for edge in debug_rays)
            if not weak_scan_edge:
                final_quad = scan_quad

    return final_quad, quad_ordered, mask, debug_rays



def intersect_lines(p1, d1, p2, d2):
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 1e-10:
        return None

    diff = p2 - p1
    t = (diff[0] * d2[1] - diff[1] * d2[0]) / cross
    return p1 + t * d1


def offset_quad_edges(quad, offsets, image_shape):
    pts = order_points(quad.reshape(4, 2)).astype(np.float64)
    centroid = pts.mean(axis=0)

    offset_lines = []
    for i, offset in enumerate(offsets):
        p1 = pts[i]
        p2 = pts[(i + 1) % 4]
        edge = p2 - p1
        length = np.linalg.norm(edge)
        if length < 1e-6:
            return None

        edge_dir = edge / length
        normal = np.array([-edge_dir[1], edge_dir[0]])
        mid = (p1 + p2) / 2

        if np.dot(normal, mid - centroid) < 0:
            normal = -normal

        offset_lines.append((mid + normal * offset, edge_dir))

    new_pts = []
    for i in range(4):
        p1, d1 = offset_lines[i]
        p2, d2 = offset_lines[(i + 1) % 4]
        pt = intersect_lines(p1, d1, p2, d2)
        if pt is None:
            return None
        new_pts.append(pt)

    h, w = image_shape[:2]
    new_pts = np.array(new_pts, dtype=np.float64)
    new_pts[:, 0] = np.clip(new_pts[:, 0], 0, w - 1)
    new_pts[:, 1] = np.clip(new_pts[:, 1], 0, h - 1)
    return np.int32(new_pts).reshape(-1, 1, 2)


def model_offsets_by_view(approx_carpet, view):
    pts = order_points(approx_carpet.reshape(4, 2)).astype(np.float64)

    top_len = np.linalg.norm(pts[1] - pts[0])
    right_len = np.linalg.norm(pts[2] - pts[1])
    bottom_len = np.linalg.norm(pts[2] - pts[3])
    left_len = np.linalg.norm(pts[3] - pts[0])

    long_side = (top_len + bottom_len) / 2
    short_side = (left_len + right_len) / 2
    if long_side <= 0 or short_side <= 0:
        return None

    if view == "top_down":
        offsets = [
            0.10 * short_side,
            0.055 * long_side,
            0.10 * short_side,
            0.055 * long_side,
        ]
    elif view == "side":
        offsets = [
            0.07 * short_side,
            0.055 * long_side,
            0.18 * short_side,
            0.065 * long_side,
        ]
    else:
        offsets = [
            0.07 * short_side,
            0.045 * long_side,
            0.18 * short_side,
            0.045 * long_side,
        ]

    return offsets


def frequency_profile_for_view(view, edge_index=None):
    profile = {
        "palette_fraction": 0.24,
        "palette_max_px": 60,
        "smooth_window": 7,
        "baseline_min": 0.28,
        "stable_fraction": 0.08,
        "stable_min_px": 5,
        "stable_max_px": 14,
        "search_start_fraction": 0.10,
        "search_end_fraction": 0.95,
        "drop_min": 0.10,
        "drop_fraction": 0.18,
        "before_min": 0.35,
        "after_min": 0.55,
        "early_weight": 0.05,
        "search_scale": 1.22,
        "upper_scale": 1.28,
        "miss_fraction": 0.08,
        "miss_min_px": 4,
    }

    if view == "top_down":
        profile.update({
            "palette_fraction": 0.34,
            "palette_max_px": 70,
            "smooth_window": 5,
            "baseline_min": 0.24,
            "search_scale": 1.12,
            "upper_scale": 1.14,
            "miss_fraction": 0.06,
        })
    elif view == "front":
        profile.update({
            "palette_fraction": 0.18,
            "palette_max_px": 45,
            "search_start_fraction": 0.09,
            "search_end_fraction": 0.88,
            "upper_scale": 1.20,
        })
    elif view == "side":
        profile.update({
            "palette_fraction": 0.14,
            "palette_max_px": 38,
            "baseline_min": 0.24,
            "stable_fraction": 0.06,
            "search_start_fraction": 0.07,
            "search_end_fraction": 0.78,
            "drop_min": 0.08,
            "drop_fraction": 0.14,
            "before_min": 0.30,
            "after_min": 0.50,
            "early_weight": 0.09,
            "search_scale": 1.05,
            "upper_scale": 1.16,
            "miss_fraction": 0.06,
        })

    if view in ("front", "side") and edge_index == 2:
        profile.update({
            "search_scale": 0.92 if view == "side" else 1.00,
            "upper_scale": 0.82 if view == "side" else 0.95,
            "early_weight": 0.12 if view == "side" else 0.07,
        })

    return profile


def color_frequency_key(hsv_pixel):
    h_val, s_val, v_val = [int(x) for x in hsv_pixel]

    if v_val < 70 and s_val < 120:
        return ("dark", v_val // 18)

    if s_val < 75:
        return ("gray", v_val // 24)

    return ("hsv", h_val // 10, s_val // 32, v_val // 32)


def collect_edge_palette(hsv, p1, p2, normal, max_offset, n_samples=70):
    h_img, w_img = hsv.shape[:2]
    counts = {}
    total = 0

    palette_stop = max(8, int(max_offset))
    for j in range(n_samples):
        t = j / max(n_samples - 1, 1)
        sample = p1 + t * (p2 - p1)
        for step in range(2, palette_stop + 1):
            probe = sample + normal * step
            px, py = int(round(probe[0])), int(round(probe[1]))
            if px < 0 or py < 0 or px >= w_img or py >= h_img:
                continue

            h_val, s_val, v_val = hsv[py, px]
            if v_val > 235 and s_val < 60:
                continue

            key = color_frequency_key(hsv[py, px])
            counts[key] = counts.get(key, 0) + 1
            total += 1

    if total == 0:
        return set()

    sorted_counts = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    palette = set()
    covered = 0

    for key, count in sorted_counts:
        if count / total < 0.008 and len(palette) >= 6:
            break
        palette.add(key)
        covered += count
        if covered / total >= 0.88 or len(palette) >= 16:
            break

    return palette


def key_matches_palette(key, palette):
    if key in palette:
        return True

    kind = key[0]
    if kind not in ("dark", "gray"):
        return False

    key_level = key[1]
    for palette_key in palette:
        if palette_key[0] == kind and abs(palette_key[1] - key_level) <= 1:
            return True

    return False


def distance_color_counts(hsv, p1, p2, normal, max_offset, n_samples):
    h_img, w_img = hsv.shape[:2]
    counts_by_step = []

    for step in range(1, max_offset + 1):
        counts = {}
        total = 0

        for j in range(n_samples):
            t = j / max(n_samples - 1, 1)
            sample = p1 + t * (p2 - p1)
            probe = sample + normal * step
            px, py = int(round(probe[0])), int(round(probe[1]))
            if px < 0 or py < 0 or px >= w_img or py >= h_img:
                continue

            h_val, s_val, v_val = hsv[py, px]
            if v_val > 235 and s_val < 60:
                continue

            key = color_frequency_key(hsv[py, px])
            counts[key] = counts.get(key, 0) + 1
            total += 1

        counts_by_step.append((counts, total))

    return counts_by_step


def dominant_palette_from_band(counts_by_step, start_step, end_step):
    counts = {}
    total = 0

    for step in range(start_step, end_step + 1):
        if step < 1 or step > len(counts_by_step):
            continue
        step_counts, step_total = counts_by_step[step - 1]
        total += step_total
        for key, count in step_counts.items():
            counts[key] = counts.get(key, 0) + count

    if total == 0:
        return set()

    palette = set()
    covered = 0
    for key, count in sorted(counts.items(), key=lambda item: item[1], reverse=True):
        palette.add(key)
        covered += count
        if len(palette) >= 4 or covered / total >= 0.75:
            break

    return palette


def palette_ratio_for_step(counts, total, palette):
    if total == 0:
        return 0.0

    matching = 0
    for key, count in counts.items():
        if key_matches_palette(key, palette):
            matching += count

    return matching / total


def dominant_key_matches_palette(counts, palette):
    if not counts:
        return False
    dominant_key = max(counts.items(), key=lambda item: item[1])[0]
    return key_matches_palette(dominant_key, palette)


def smooth_values(values, window_size=5):
    if not values:
        return []

    radius = window_size // 2
    smoothed = []
    for idx in range(len(values)):
        start = max(0, idx - radius)
        end = min(len(values), idx + radius + 1)
        smoothed.append(float(np.mean(values[start:end])))

    return smoothed


def first_stable_frequency_change(counts_by_step, expected_offset, min_offset,
                                  view="unknown", edge_index=None):
    max_offset = len(counts_by_step)
    if max_offset < 8:
        return None

    profile = frequency_profile_for_view(view, edge_index)
    band_start = 2
    band_end = min(
        max_offset,
        max(
            8,
            min(
                int(profile["palette_max_px"]),
                int(expected_offset * profile["palette_fraction"]),
            ),
        ),
    )
    reference_palette = dominant_palette_from_band(counts_by_step, band_start, band_end)
    if not reference_palette:
        return None

    ratios = [
        palette_ratio_for_step(counts, total, reference_palette)
        for counts, total in counts_by_step
    ]
    smoothed = smooth_values(ratios, window_size=int(profile["smooth_window"]))

    baseline_slice = smoothed[band_start - 1:band_end]
    baseline = float(np.median(baseline_slice)) if baseline_slice else 0.0
    if baseline < profile["baseline_min"]:
        return None

    stable_window = max(
        int(profile["stable_min_px"]),
        min(
            int(profile["stable_max_px"]),
            int(expected_offset * profile["stable_fraction"]),
        ),
    )
    search_start = max(
        band_end + 1,
        int(min_offset),
        int(expected_offset * profile["search_start_fraction"]),
    )
    search_end = min(
        max_offset - stable_window + 1,
        max(
            search_start + stable_window,
            int(expected_offset * profile["search_end_fraction"]),
        ),
    )

    best_step = None
    best_score = -float("inf")
    min_drop = max(profile["drop_min"], baseline * profile["drop_fraction"])

    for step in range(search_start, search_end + 1):
        before = smoothed[max(0, step - stable_window - 1):step - 1]
        after = smoothed[step - 1:step - 1 + stable_window]
        if len(before) < max(3, stable_window // 2) or len(after) < stable_window:
            continue

        avg_before = float(np.mean(before))
        avg_after = float(np.mean(after))
        drop = avg_before - avg_after

        reference_before = 0
        non_reference_after = 0
        for check_step in range(max(1, step - stable_window), step):
            counts, _ = counts_by_step[check_step - 1]
            if dominant_key_matches_palette(counts, reference_palette):
                reference_before += 1

        for check_step in range(step, step + stable_window):
            counts, _ = counts_by_step[check_step - 1]
            if not dominant_key_matches_palette(counts, reference_palette):
                non_reference_after += 1

        reference_before_ratio = reference_before / stable_window
        non_reference_after_ratio = non_reference_after / stable_window

        if avg_before < baseline * 0.45:
            continue
        if drop < min_drop:
            continue
        if non_reference_after_ratio < profile["after_min"]:
            continue
        if reference_before_ratio < profile["before_min"]:
            continue

        early_bonus = 1.0 - (step / max(search_end, 1))
        score = (
            drop
            + 0.20 * non_reference_after_ratio
            + 0.10 * reference_before_ratio
            + profile["early_weight"] * early_bonus
        )

        if score > best_score:
            best_score = score
            best_step = step

    if best_step is None:
        return None

    return float(max(search_start, best_step - 1))


def offset_from_color_frequency(hsv, p1, p2, normal, expected_offset,
                                min_offset, n_samples=70,
                                cut_on_frequency_change=False,
                                view="unknown", edge_index=None):
    h_img, w_img = hsv.shape[:2]
    profile = frequency_profile_for_view(view, edge_index)
    palette_limit = expected_offset
    if cut_on_frequency_change:
        palette_limit = max(
            8,
            min(
                profile["palette_max_px"],
                expected_offset * profile["palette_fraction"],
            ),
        )

    palette = collect_edge_palette(
        hsv,
        p1,
        p2,
        normal,
        palette_limit,
        n_samples=n_samples,
    )
    if not palette:
        return expected_offset

    lower_limit = max(2, int(min_offset))
    upper_limit = max(lower_limit + 2, int(expected_offset * profile["upper_scale"]))
    if cut_on_frequency_change:
        search_limit = max(
            lower_limit + 24,
            int(expected_offset * profile["search_scale"]),
        )
    else:
        search_limit = max(
            int(expected_offset * profile["search_scale"]),
            int(expected_offset + 8),
        )
    miss_limit = max(
        int(profile["miss_min_px"]),
        int(expected_offset * profile["miss_fraction"]),
    )

    if cut_on_frequency_change:
        counts_by_step = distance_color_counts(
            hsv,
            p1,
            p2,
            normal,
            search_limit,
            n_samples,
        )
        change_offset = first_stable_frequency_change(
            counts_by_step,
            expected_offset,
            lower_limit,
            view=view,
            edge_index=edge_index,
        )
        if change_offset is not None:
            return float(np.clip(change_offset, lower_limit, upper_limit))

    offsets = []
    for j in range(n_samples):
        t = j / max(n_samples - 1, 1)
        sample = p1 + t * (p2 - p1)
        last_match = None
        misses = 0
        seen_table = False

        for step in range(1, search_limit + 1):
            probe = sample + normal * step
            px, py = int(round(probe[0])), int(round(probe[1]))
            if px < 0 or py < 0 or px >= w_img or py >= h_img:
                break

            key = color_frequency_key(hsv[py, px])
            if key_matches_palette(key, palette):
                last_match = step
                misses = 0
                if step >= lower_limit:
                    seen_table = True
                continue

            if step < lower_limit:
                continue

            misses += 1
            if seen_table and misses >= miss_limit:
                break

        if last_match is not None:
            offsets.append(float(last_match))

    if len(offsets) < max(5, n_samples // 5):
        return expected_offset

    offset = float(np.median(offsets))
    return float(np.clip(offset, lower_limit, upper_limit))


def estimate_table_quad_by_view(image, approx_carpet, view, scan_quad=None):
    offsets = model_offsets_by_view(approx_carpet, view)
    if offsets is None:
        return scan_quad

    if hasattr(image, "shape") and len(image.shape) >= 2:
        image_shape = image.shape
    else:
        image_shape = image

    if not hasattr(image, "shape") or len(image.shape) < 3:
        model_quad = offset_quad_edges(approx_carpet, offsets, image_shape)
        return model_quad if model_quad is not None else scan_quad

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    pts = order_points(approx_carpet.reshape(4, 2)).astype(np.float64)
    centroid = pts.mean(axis=0)
    refined_offsets = []

    for i, expected_offset in enumerate(offsets):
        p1 = pts[i]
        p2 = pts[(i + 1) % 4]
        edge = p2 - p1
        length = np.linalg.norm(edge)
        if length < 1e-6:
            refined_offsets.append(expected_offset)
            continue

        edge_dir = edge / length
        normal = np.array([-edge_dir[1], edge_dir[0]])
        mid = (p1 + p2) / 2
        if np.dot(normal, mid - centroid) < 0:
            normal = -normal

        cut_on_change = view in ("front", "side") and i == 2
        refined_offsets.append(
            offset_from_color_frequency(
                hsv,
                p1,
                p2,
                normal,
                expected_offset,
                min_offset=max(4, expected_offset * 0.12),
                cut_on_frequency_change=cut_on_change,
                view=view,
                edge_index=i,
            )
        )

    color_quad = offset_quad_edges(approx_carpet, refined_offsets, image_shape)
    return color_quad if color_quad is not None else scan_quad


def order_points(pts):
    pts = pts.astype("float32")
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    sorted_idx = np.argsort(angles)
    pts = pts[sorted_idx]
    sums = pts.sum(axis=1)
    tl_idx = np.argmin(sums)
    pts = np.roll(pts, -tl_idx, axis=0)
    return pts


def rotate_warp_order(pts, quarter_turns):
    quarter_turns = quarter_turns % 4
    if quarter_turns == 0:
        return pts
    if quarter_turns == 1:
        return pts[[3, 0, 1, 2]]
    if quarter_turns == 2:
        return pts[[2, 3, 0, 1]]
    return pts[[1, 2, 3, 0]]


def order_points_for_warp(table_quad, view):
    pts = order_points(table_quad.reshape(4, 2)).astype(np.float32)
    top_len, right_len, bottom_len, left_len = quad_edge_lengths(pts)

    if view == "top_down":
        if (top_len + bottom_len) < (left_len + right_len):
            left_mid_y = 0.5 * (pts[0, 1] + pts[3, 1])
            right_mid_y = 0.5 * (pts[1, 1] + pts[2, 1])
            pts = rotate_warp_order(pts, 1 if left_mid_y <= right_mid_y else 3)

    return pts


def warp_destination_for_view(view, width, height):
    if view in ("front", "side"):
        return np.array([
            [0, height - 1],
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
        ], dtype=np.float32)

    return np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1],
    ], dtype=np.float32)


def warp_table(image, table_quad, view="front", width=1000, height=500):
    src = order_points_for_warp(table_quad, view)
    dst = warp_destination_for_view(view, width, height)
    transform = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(image, transform, (width, height))
    return warped


def build_gui_consistent_warp(image):
    """Match the GUI's warped-table output by reusing table_logic + GUI warp code."""
    try:
        import table_logic
        import table_logic_gui
    except Exception:
        return None

    view = table_logic.resolve_view(image, table_logic.DEFAULTS)
    table_quad, _, _, _ = table_logic.detect_table(image.copy(), table_logic.DEFAULTS)
    if table_quad is None or len(table_quad) != 4:
        return None

    warped, _ = table_logic_gui.warp_table_view_consistent(image, table_quad, view)
    return warped

# ---------------------------------------------------------------------------
# Ball segmentation helpers
# Source: ball.py
# ---------------------------------------------------------------------------

import cv2
import numpy as np
import os

ELONGATED_SPLIT_ASPECT = 1.55
ELONGATED_SPLIT_MIN_AREA = 900.0
ELONGATED_SPLIT_MAX_CIRCULARITY = 0.60
LOW_CIRC_SPLIT_SIZE_RATIO = 1.28
LOW_CIRC_SPLIT_AREA_RATIO = 0.95
LOW_CIRC_SPLIT_MAX_CIRCULARITY = 0.68
POCKET_REJECT_RADIUS = 0.75
POCKET_REJECT_EDGE_FACTOR = 0.80
EDGE_FRAGMENT_REJECT_FACTOR = 0.40
EDGE_FRAGMENT_MAX_CIRCULARITY = 0.62
EDGE_FRAGMENT_MAX_AREA_RATIO = 0.70
OVERSIZED_OPEN_SCALES = (0.45, 0.55, 0.65)
OVERSIZED_COMPONENT_MIN_AREA_RATIO = 0.25
OVERSIZED_COMPONENT_MIN_CIRCULARITY = 0.78
OVERSIZED_COMPONENT_MIN_SIZE_RATIO = 0.45
OVERSIZED_COMPONENT_MAX_SIZE_RATIO = 1.35
OVERSIZED_COMPONENT_MIN_EDGE_FACTOR = 0.45
OVERSIZED_NEAR_EDGE_MAX_CIRCULARITY = 0.80
OVERSIZED_NEAR_EDGE_MAX_EDGE_FACTOR = 0.55
OVERSIZED_NEAR_EDGE_MIN_AREA_RATIO = 0.95
OVERSIZED_OVERFILLED_EDGE_FACTOR = 0.50
OVERSIZED_OVERFILLED_MIN_AREA_RATIO = 1.00
POCKET_SHADOW_EDGE_FACTOR = 0.55
POCKET_SHADOW_MIN_BBOX_AREA_RATIO = 1.15
POCKET_SHADOW_MAX_V_MEAN = 90.0
POCKET_FRAGMENT_EDGE_FACTOR = 0.38
POCKET_FRAGMENT_MAX_AREA_RATIO = 0.45
POCKET_FRAGMENT_MAX_BBOX_AREA_RATIO = 0.60
POCKET_FRAGMENT_MAX_CIRCULARITY = 0.76

def get_expected_ball_area(cx, cy, table_quad):
    """Estimate ball area and diameter at a table position under perspective."""
    pts = table_quad.reshape(-1, 2).astype(np.float32)

    sorted_by_y = pts[np.argsort(pts[:, 1])]
    top_pts    = sorted_by_y[:2]  # smallest y = top of image = far from camera
    bottom_pts = sorted_by_y[2:]  # largest y = bottom of image = close to camera

    top_y    = np.mean(top_pts[:, 1])
    bottom_y = np.mean(bottom_pts[:, 1])

    top_width    = np.linalg.norm(top_pts[1]    - top_pts[0])
    bottom_width = np.linalg.norm(bottom_pts[1] - bottom_pts[0])

    t = np.clip((cy - top_y) / (bottom_y - top_y), 0.0, 1.0)

    expected_width = top_width + t * (bottom_width - top_width)

    expected_diameter = expected_width / 18.0
    expected_area     = np.pi * (expected_diameter / 2) ** 2

    return expected_area, expected_diameter

def detect_dark_balls(image, table_mask, hsv, pts):
    """Run a dedicated pass for very dark circular balls."""
    lower_dark = np.array([0,   0,  0])
    upper_dark = np.array([180, 255, 60])  # V<60 = dark
    dark_blob_mask = cv2.inRange(hsv, lower_dark, upper_dark)
    dark_blob_mask = cv2.bitwise_and(dark_blob_mask, dark_blob_mask, mask=table_mask)

    eroded_table = cv2.erode(table_mask, 
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20)))
    dark_blob_mask = cv2.bitwise_and(dark_blob_mask, dark_blob_mask, mask=eroded_table)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dark_blob_mask = cv2.morphologyEx(dark_blob_mask, cv2.MORPH_OPEN, kernel)
    dark_blob_mask = cv2.morphologyEx(dark_blob_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(dark_blob_mask, cv2.RETR_EXTERNAL, 
                                   cv2.CHAIN_APPROX_SIMPLE)

    dark_balls = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 200 or area > 5000:
            continue

        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue

        circularity = (4 * np.pi * area) / (perimeter ** 2)
        if circularity < 0.45:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect_ratio = bw / bh
        if aspect_ratio < 0.6 or aspect_ratio > 1.4:
            continue

        dark_balls.append((x, y, bw, bh))

    return dark_balls

def detect_balls(image, table_quad, debug_dir, name, ext,
                 felt_h_margin=8, felt_s_margin=40, felt_v_margin=50,
                 dark_s_max=60, dark_v_max=25,
                 erode_table=15, morph_kernel=5,
                 area_min=150, area_max=6000, circularity_min=40,
                 aspect_min=25, aspect_max=400):
    """Segment and filter ball candidates inside the detected table."""

    name = name[:name.rfind('.')]
    debug_image = image.copy()
    mp = {
        "felt_h_margin": felt_h_margin,
        "felt_s_margin": felt_s_margin,
        "felt_v_margin": felt_v_margin,
        "dark_s_max":    dark_s_max,
        "dark_v_max":    dark_v_max,
        "erode_table":   erode_table,
        "morph_kernel":  morph_kernel,
    }

    cp = {
        "min_abs_area":    area_min,
        "area_max":        area_max,
        "circularity_min": circularity_min,  # x100, same as tuner
        "aspect_min":      aspect_min,       # x100, same as tuner
        "aspect_max":      aspect_max,       # x100, same as tuner
    }

    ball_mask, hsv, pts, felt_h, felt_s, felt_v = build_mask(image, table_quad, mp)
    accepted, rejected = filter_contours(ball_mask, table_quad, cp, hsv_image=hsv)

    balls = []
    for (x, y, bw, bh, cx, cy) in accepted:
        balls.append({
            "x": int(x), "y": int(y),
            "w": int(bw), "h": int(bh),
            "cx": int(cx), "cy": int(cy)
        })
        cv2.rectangle(debug_image, (x, y), (x+bw, y+bh), (0, 255, 0), 2)
        cv2.circle(debug_image, (cx, cy), 3, (0, 0, 255), -1)
        cv2.putText(debug_image, f"{len(balls)}", (x, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    cv2.polylines(debug_image, [pts], True, (255, 0, 0), 2)
    cv2.imwrite(os.path.join(debug_dir, f"{name}_ball_mask.png"),    ball_mask)
    cv2.imwrite(os.path.join(debug_dir, f"{name}_balls_debug{ext}"), debug_image)

    print(f"[{name}] Detected {len(balls)} balls")
    return balls

def build_mask(image, table_quad, mp):
    """Build the main non-felt candidate mask for ball detection."""
    h, w = image.shape[:2]
    pts  = table_quad.reshape(-1, 2).astype(np.int32)

    table_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(table_mask, [pts], 255)

    k_size           = max(3, mp["erode_table"] | 1)
    erode_kernel     = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    table_mask_inner = cv2.erode(table_mask, erode_kernel)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    M = cv2.moments(pts.reshape(-1, 1, 2))
    if M["m00"] == 0:
        return np.zeros((h, w), dtype=np.uint8), hsv, pts, 0, 0, 0
    cx_t = int(M["m10"] / M["m00"])
    cy_t = int(M["m01"] / M["m00"])
    patch  = hsv[max(0, cy_t-15):cy_t+15, max(0, cx_t-15):cx_t+15]
    felt_h = float(np.median(patch[:,:,0]))
    felt_s = float(np.median(patch[:,:,1]))
    felt_v = float(np.median(patch[:,:,2]))

    lower_felt = np.array([max(0,   felt_h - mp["felt_h_margin"]),
                           max(0,   felt_s - mp["felt_s_margin"]),
                           max(0,   felt_v - mp["felt_v_margin"])])
    upper_felt = np.array([min(180, felt_h + mp["felt_h_margin"]), 255, 255])

    blue_mask = cv2.inRange(hsv, lower_felt, upper_felt)
    non_blue  = cv2.bitwise_not(blue_mask)
    ball_mask = cv2.bitwise_and(non_blue, non_blue, mask=table_mask_inner)

    lower_dark = np.array([0, 0, 0])
    upper_dark = np.array([180, mp["dark_s_max"], mp["dark_v_max"]])
    dark_mask  = cv2.inRange(hsv, lower_dark, upper_dark)
    ball_mask  = cv2.bitwise_and(ball_mask, cv2.bitwise_not(dark_mask))

    mk     = max(3, mp["morph_kernel"] | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))
    ball_mask = cv2.morphologyEx(ball_mask, cv2.MORPH_OPEN,  kernel)
    ball_mask = cv2.morphologyEx(ball_mask, cv2.MORPH_CLOSE, kernel)

    return ball_mask, hsv, pts, felt_h, felt_s, felt_v


def estimate_merge_count(area_ratio, size_ratio):
    """Estimate how many balls may be contained in a merged contour."""
    if area_ratio >= 3.30 or size_ratio >= 2.90:
        return 4
    if area_ratio >= 2.45 or size_ratio >= 2.20:
        return 3
    return 2


def extract_split_seeds(roi_mask, expected_diameter, target_count, allow_geometric_fallback=False):
    """Find seed points for splitting a merged ball contour."""
    max_seed_count = max(2, min(int(target_count), 4))
    binary_mask = (roi_mask > 0).astype(np.uint8)

    for scale in (0.18, 0.24, 0.30):
        kernel_size = max(3, int(round(expected_diameter * scale)))
        kernel_size |= 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        eroded = cv2.erode(binary_mask, kernel)
        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(eroded, connectivity=8)
        if 2 <= num_labels - 1 <= max_seed_count:
            components = []
            for label in range(1, num_labels):
                area = int(stats[label, cv2.CC_STAT_AREA])
                if area < 5:
                    continue
                cx, cy = centroids[label]
                components.append((area, (float(cx), float(cy))))
            if len(components) >= 2:
                components.sort(key=lambda item: item[0], reverse=True)
                return [seed for _, seed in components[:max_seed_count]]

    dist = cv2.distanceTransform(binary_mask, cv2.DIST_L2, 5)
    max_dist = float(dist.max())
    if max_dist <= 0.0:
        return []

    peak_kernel_size = max(3, int(round(expected_diameter * 0.55)))
    peak_kernel_size |= 1
    peak_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (peak_kernel_size, peak_kernel_size))
    dilated = cv2.dilate(dist, peak_kernel)
    min_peak = max(max_dist * 0.45, expected_diameter * 0.12)
    peak_mask = np.logical_and(dist >= dilated - 1e-6, dist >= min_peak).astype(np.uint8)

    peak_count, peak_labels, peak_stats, _ = cv2.connectedComponentsWithStats(peak_mask, connectivity=8)
    peaks = []
    for label in range(1, peak_count):
        if int(peak_stats[label, cv2.CC_STAT_AREA]) <= 0:
            continue
        ys, xs = np.where(peak_labels == label)
        if xs.size == 0:
            continue
        values = dist[ys, xs]
        best_idx = int(np.argmax(values))
        peaks.append((float(values[best_idx]), (float(xs[best_idx]), float(ys[best_idx]))))

    if len(peaks) >= 2:
        peaks.sort(key=lambda item: item[0], reverse=True)
        return [seed for _, seed in peaks[:max_seed_count]]

    if not allow_geometric_fallback:
        return []

    ys, xs = np.where(binary_mask > 0)
    if xs.size < max_seed_count * 12:
        return []

    pixels = np.column_stack((xs, ys)).astype(np.float32)
    mean = pixels.mean(axis=0)
    centered = pixels - mean
    cov = centered.T @ centered / max(len(pixels), 1)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    primary_axis = eigenvectors[:, int(np.argmax(eigenvalues))]
    projections = centered @ primary_axis

    spread_primary = float(np.std(projections))
    spread_secondary = float(np.std(centered @ eigenvectors[:, 1 - int(np.argmax(eigenvalues))]))
    if spread_primary < expected_diameter * 0.22:
        return []
    if spread_primary < spread_secondary * 1.08 and max_seed_count <= 2:
        return []

    seeds = []
    for q in np.linspace(0.18, 0.82, max_seed_count):
        target_projection = float(np.quantile(projections, q))
        best_idx = int(np.argmin(np.abs(projections - target_projection)))
        candidate = (float(pixels[best_idx, 0]), float(pixels[best_idx, 1]))
        if any(np.hypot(candidate[0] - sx, candidate[1] - sy) < expected_diameter * 0.22
               for sx, sy in seeds):
            continue
        seeds.append(candidate)

    if len(seeds) >= 2:
        return seeds

    return []


def split_contour_by_seeds(cnt, bbox, seeds, expected_area):
    """Assign contour pixels to the nearest split seed and rebuild pieces."""
    x, y, bw, bh = bbox
    contour_area = cv2.contourArea(cnt)
    local_cnt = cnt.copy()
    local_cnt[:, 0, 0] -= x
    local_cnt[:, 0, 1] -= y

    roi_mask = np.zeros((bh, bw), dtype=np.uint8)
    cv2.drawContours(roi_mask, [local_cnt], -1, 255, thickness=-1)

    ys, xs = np.where(roi_mask > 0)
    if xs.size == 0:
        return [cnt]

    pixels = np.column_stack((xs, ys)).astype(np.float32)
    seed_array = np.array(seeds, dtype=np.float32)
    distances = np.sum((pixels[:, None, :] - seed_array[None, :, :]) ** 2, axis=2)
    labels = np.argmin(distances, axis=1)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    min_piece_area = max(20.0, min(expected_area * 0.35, contour_area / max(1, len(seeds)) * 0.50))
    split_contours = []

    for label in range(len(seeds)):
        member_mask = np.zeros((bh, bw), dtype=np.uint8)
        member_pixels = pixels[labels == label].astype(np.int32)
        if member_pixels.size == 0:
            continue

        member_mask[member_pixels[:, 1], member_pixels[:, 0]] = 255
        member_mask = cv2.morphologyEx(member_mask, cv2.MORPH_OPEN, kernel)
        member_mask = cv2.morphologyEx(member_mask, cv2.MORPH_CLOSE, kernel)

        member_contours, _ = cv2.findContours(member_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not member_contours:
            continue

        best = max(member_contours, key=cv2.contourArea)
        if cv2.contourArea(best) < min_piece_area:
            continue

        best = best + np.array([[[x, y]]], dtype=best.dtype)
        split_contours.append(best)

    return split_contours if len(split_contours) >= 2 else [cnt]


def salvage_oversized_contour(cnt, table_quad, expected_area, expected_diameter):
    """Recover valid ball-like components from an oversized contour."""
    x, y, bw, bh = cv2.boundingRect(cnt)
    local_cnt = cnt.copy()
    local_cnt[:, 0, 0] -= x
    local_cnt[:, 0, 1] -= y
    table_poly = table_quad.reshape(-1, 1, 2).astype(np.int32)

    roi_mask = np.zeros((bh, bw), dtype=np.uint8)
    cv2.drawContours(roi_mask, [local_cnt], -1, 255, thickness=-1)

    min_component_area = max(40.0, expected_area * OVERSIZED_COMPONENT_MIN_AREA_RATIO)

    for scale in OVERSIZED_OPEN_SCALES:
        kernel_size = max(5, int(round(expected_diameter * scale)))
        kernel_size |= 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        opened = cv2.morphologyEx(roi_mask, cv2.MORPH_OPEN, kernel)

        local_components, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        salvaged = []
        for component in local_components:
            area = cv2.contourArea(component)
            if area < min_component_area:
                continue

            perimeter = cv2.arcLength(component, True)
            if perimeter <= 0:
                continue

            circularity = (4 * np.pi * area) / (perimeter ** 2)
            if circularity < OVERSIZED_COMPONENT_MIN_CIRCULARITY:
                continue

            cx, cy, cw, ch = cv2.boundingRect(component)
            min_size = min(cw, ch)
            max_size = max(cw, ch)
            if min_size < expected_diameter * OVERSIZED_COMPONENT_MIN_SIZE_RATIO:
                continue
            if max_size > expected_diameter * OVERSIZED_COMPONENT_MAX_SIZE_RATIO:
                continue

            gcx = x + cx + cw // 2
            gcy = y + cy + ch // 2
            edge_dist = cv2.pointPolygonTest(table_poly, (float(gcx), float(gcy)), True)
            if edge_dist < expected_diameter * OVERSIZED_COMPONENT_MIN_EDGE_FACTOR:
                continue

            component_expected_area, component_expected_diameter = get_expected_ball_area(
                gcx, gcy, table_quad
            )
            component_area_ratio = area / max(component_expected_area, 1.0)
            if (
                circularity <= OVERSIZED_NEAR_EDGE_MAX_CIRCULARITY
                and edge_dist < component_expected_diameter * OVERSIZED_NEAR_EDGE_MAX_EDGE_FACTOR
                and component_area_ratio >= OVERSIZED_NEAR_EDGE_MIN_AREA_RATIO
            ):
                continue
            if (
                edge_dist < component_expected_diameter * OVERSIZED_OVERFILLED_EDGE_FACTOR
                and component_area_ratio > OVERSIZED_OVERFILLED_MIN_AREA_RATIO
            ):
                continue

            salvaged.append(component + np.array([[[x, y]]], dtype=component.dtype))

        if salvaged:
            return salvaged

    return []


def split_merged_contour(cnt, table_quad):
    """Split a contour that likely contains multiple touching balls."""
    x, y, bw, bh = cv2.boundingRect(cnt)
    bcx, bcy = x + bw // 2, y + bh // 2
    table_poly = table_quad.reshape(-1, 1, 2).astype(np.int32)

    expected_area, expected_diameter = get_expected_ball_area(bcx, bcy, table_quad)
    if expected_area <= 0 or expected_diameter <= 0:
        return [cnt]

    area = cv2.contourArea(cnt)
    area_ratio = area / max(expected_area, 1.0)
    size_ratio = max(bw, bh) / max(expected_diameter, 1.0)
    edge_dist = cv2.pointPolygonTest(table_poly, (float(bcx), float(bcy)), True)
    perimeter = cv2.arcLength(cnt, True)
    circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0
    aspect_ratio = max(bw, bh) / max(1.0, min(bw, bh))
    elongated_merge_candidate = (
        aspect_ratio >= ELONGATED_SPLIT_ASPECT
        and area >= ELONGATED_SPLIT_MIN_AREA
        and circularity <= ELONGATED_SPLIT_MAX_CIRCULARITY
    )
    low_circularity_merge_candidate = (
        size_ratio >= LOW_CIRC_SPLIT_SIZE_RATIO
        and area_ratio >= LOW_CIRC_SPLIT_AREA_RATIO
        and circularity <= LOW_CIRC_SPLIT_MAX_CIRCULARITY
    )

    if (
        area_ratio < 1.35
        and size_ratio < 1.45
        and not elongated_merge_candidate
        and not low_circularity_merge_candidate
    ):
        return [cnt]
    if area_ratio > 4.50 or size_ratio > 3.25:
        salvaged = salvage_oversized_contour(cnt, table_quad, expected_area, expected_diameter)
        if salvaged:
            split_parts = []
            for part in salvaged:
                split_parts.extend(split_merged_contour(part, table_quad))
            return split_parts
        return [cnt]
    if (
        min(bw, bh) < expected_diameter * 0.65
        and not elongated_merge_candidate
        and not low_circularity_merge_candidate
    ):
        return [cnt]

    roi_mask = np.zeros((bh, bw), dtype=np.uint8)
    local_cnt = cnt.copy()
    local_cnt[:, 0, 0] -= x
    local_cnt[:, 0, 1] -= y
    cv2.drawContours(roi_mask, [local_cnt], -1, 255, thickness=-1)

    seeds = extract_split_seeds(
        roi_mask,
        expected_diameter=expected_diameter,
        target_count=estimate_merge_count(area_ratio, size_ratio),
        allow_geometric_fallback=(
            (
                edge_dist < expected_diameter * 0.75
                or area_ratio > 1.80
                or size_ratio > 1.85
                or low_circularity_merge_candidate
            )
            and (
                circularity > 0.56
                or area_ratio > 1.75
                or low_circularity_merge_candidate
            )
        ),
    )
    if len(seeds) < 2:
        return [cnt]

    return split_contour_by_seeds(cnt, (x, y, bw, bh), seeds, expected_area)


def ordered_table_points(table_quad):
    """Return ordered table points as floating-point coordinates."""
    pts = table_quad.reshape(-1, 2).astype(np.float32)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]
    start = int(np.argmin(pts[:, 0] + pts[:, 1]))
    return np.roll(pts, -start, axis=0)


def estimate_pocket_centers(table_quad):
    """Estimate the six pocket centers from the table quadrilateral."""
    pts = ordered_table_points(table_quad)
    pockets = [tuple(point) for point in pts]
    edge_lengths = [
        float(np.linalg.norm(pts[(idx + 1) % 4] - pts[idx]))
        for idx in range(4)
    ]
    long_edges = np.argsort(edge_lengths)[-2:]
    for edge_idx in long_edges:
        p1 = pts[edge_idx]
        p2 = pts[(edge_idx + 1) % 4]
        pockets.append(tuple((p1 + p2) * 0.5))
    return pockets


def filter_contours(ball_mask, table_quad, cp, hsv_image=None):
    """Filter raw contours into final ball bounding boxes."""
    raw_contours, _ = cv2.findContours(ball_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = []
    for cnt in raw_contours:
        contours.extend(split_merged_contour(cnt, table_quad))
    table_poly = table_quad.reshape(-1, 1, 2).astype(np.int32)
    pocket_centers = estimate_pocket_centers(table_quad)

    circ_min = cp["circularity_min"] / 100.0
    ar_min   = cp["aspect_min"]      / 100.0
    ar_max   = cp["aspect_max"]      / 100.0

    accepted, rejected = [], []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        x, y, bw, bh = cv2.boundingRect(cnt)
        bcx, bcy = x + bw // 2, y + bh // 2

        expected_area, expected_diameter = get_expected_ball_area(bcx, bcy, table_quad)
        area_scale = expected_area / REFERENCE_BALL_AREA
        edge_dist = cv2.pointPolygonTest(table_poly, (float(bcx), float(bcy)), True)
        if pocket_centers:
            min_pocket_dist = min(
                float(np.hypot(bcx - px, bcy - py))
                for px, py in pocket_centers
            )
            if (
                min_pocket_dist < expected_diameter * POCKET_REJECT_RADIUS
                and edge_dist < expected_diameter * POCKET_REJECT_EDGE_FACTOR
            ):
                rejected.append((x, y, bw, bh, f"pocket={min_pocket_dist:.1f}"))
                continue
        if edge_dist < expected_diameter * 0.30:
            rejected.append((x, y, bw, bh, f"edge={edge_dist:.1f}"))
            continue

        if area < cp["min_abs_area"] * area_scale:
            rejected.append((x, y, bw, bh, "tiny"))
            continue
        if area > cp["area_max"] * area_scale:
            rejected.append((x, y, bw, bh, f"area large {area:.0f}"))
            continue

        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            rejected.append((x, y, bw, bh, "no perimeter"))
            continue

        circularity = (4 * np.pi * area) / (perimeter ** 2)
        if circularity < circ_min:
            rejected.append((x, y, bw, bh, f"circ={circularity:.2f}"))
            continue

        area_ratio = area / max(expected_area, 1.0)
        if (
            edge_dist < expected_diameter * EDGE_FRAGMENT_REJECT_FACTOR
            and circularity < EDGE_FRAGMENT_MAX_CIRCULARITY
            and area_ratio < EDGE_FRAGMENT_MAX_AREA_RATIO
        ):
            rejected.append((x, y, bw, bh, f"edgefrag={edge_dist:.1f}"))
            continue

        bbox_area_ratio = (bw * bh) / max(expected_area, 1.0)
        if (
            hsv_image is not None
            and edge_dist < expected_diameter * POCKET_SHADOW_EDGE_FACTOR
            and bbox_area_ratio > POCKET_SHADOW_MIN_BBOX_AREA_RATIO
        ):
            patch_hsv = hsv_image[y:y+bh, x:x+bw]
            if patch_hsv.size > 0:
                patch_v_mean = float(np.mean(patch_hsv[:, :, 2]))
                if patch_v_mean < POCKET_SHADOW_MAX_V_MEAN:
                    rejected.append((x, y, bw, bh, f"pocketshadow={patch_v_mean:.1f}"))
                    continue
        if (
            edge_dist < expected_diameter * POCKET_FRAGMENT_EDGE_FACTOR
            and area_ratio < POCKET_FRAGMENT_MAX_AREA_RATIO
            and bbox_area_ratio < POCKET_FRAGMENT_MAX_BBOX_AREA_RATIO
            and circularity < POCKET_FRAGMENT_MAX_CIRCULARITY
        ):
            rejected.append((x, y, bw, bh, f"pocketfrag={edge_dist:.1f}"))
            continue

        ar = bw / bh if bh > 0 else 0
        if ar < ar_min or ar > ar_max:
            rejected.append((x, y, bw, bh, f"ar={ar:.2f}"))
            continue

        accepted.append((x, y, bw, bh, bcx, bcy))

    return accepted, rejected




# ---------------------------------------------------------------------------
# Localization and task-format helpers
# Source: task1.py
# ---------------------------------------------------------------------------

import json
import cv2
import os
import numpy as np

BALL_CATEGORIES = {"Solid", "Striped", "Black", "Cue"}
FELT_H_MARGIN  = 15
FELT_S_MARGIN  = 66
FELT_V_MARGIN  = 97
DARK_S_MAX     = 41
DARK_V_MAX     = 57
ERODE_TABLE    = 3
MORPH_KERNEL   = 3
AREA_MIN       = 271
AREA_MAX       = 9724
# Expected ball contour area (px^2) on the reference resolution AREA_MIN/AREA_MAX were
# tuned for (~1920x1080 development_set images). Used to rescale those absolute
# thresholds for images of other resolutions via get_expected_ball_area().
REFERENCE_BALL_AREA = 4203.0
CIRCULARITY_MIN= 24
ASPECT_MIN     = 47
ASPECT_MAX     = 201

def load_input(json_path):
    """Load image paths from the task input JSON file."""
    with open(json_path, "r") as f:
        data = json.load(f)
    return data["image_path"]

def ensure_dir(path):
    """Create a directory if it does not already exist."""
    os.makedirs(path, exist_ok=True)

def draw_table(image, table_quad):
    """Draw the detected table quadrilateral and point indices."""
    debug = image.copy()

    if table_quad is not None:
        cv2.drawContours(debug, [table_quad], -1, (0, 255, 0), 3)

        pts = table_quad.reshape(-1, 2)

        for i, (x, y) in enumerate(pts):
            cv2.circle(debug, (int(x), int(y)), 6, (0, 0, 255), -1)
            cv2.putText(debug, str(i), (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return debug

def process_image(image_path, debug_dir,
                  felt_h_margin ,
                  felt_s_margin,
                  felt_v_margin,
                  dark_s_max,
                  dark_v_max,
                  erode_table ,
                  morph_kernel,
                  area_min,
                  area_max,
                  circularity_min,
                  aspect_min,
                  aspect_max,
                  table_params=None,
                  top_view_dir=None):
    """Process one image and return localized ball candidates."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")

    params = normalize_detect_table_params(table_params)
    table_view = resolve_view(image, params)
    params = params.copy()
    params["view"] = table_view


    table_quad, carpet_quad, mask, _ = detect_table(image.copy(), params)

    if mask is None:
        mask = np.zeros(image.shape[:2], dtype=np.uint8)

    base_name = os.path.basename(image_path)
    name, ext = os.path.splitext(base_name)

    debug_path  = os.path.join(debug_dir, f"{name[:name.rfind('.')]}_table_debug{ext}")
    mask_path   = os.path.join(debug_dir, f"{name[:name.rfind('.')]}_mask.png")
    warped_path = os.path.join(debug_dir, f"{name[:name.rfind('.')]}_warped{ext}")
    warped_path2 = os.path.join(debug_dir, f"{name[:name.rfind('.')]}_warped2{ext}")

    if table_quad is not None and len(table_quad) == 4:
        ball_quad = carpet_quad if carpet_quad is not None and len(carpet_quad) == 4 else table_quad
        debug_image  = draw_table(image, table_quad)
        warped_table = build_gui_consistent_warp(image)
        if warped_table is None:
            warped_table = warp_table(image, table_quad, view=table_view)
        balls = detect_balls(
            image, ball_quad, debug_dir, name, ext,
            felt_h_margin  = felt_h_margin,
            felt_s_margin  = felt_s_margin,
            felt_v_margin  = felt_v_margin,
            dark_s_max     = dark_s_max,
            dark_v_max     = dark_v_max,
            erode_table    = erode_table,
            morph_kernel   = morph_kernel,
            area_min       = area_min,
            area_max       = area_max,
            circularity_min= circularity_min,
            aspect_min     = aspect_min,
            aspect_max     = aspect_max,
        )
    else:
        print(f"[{name}] Table was not detected confidently.")
        debug_image  = image.copy()
        warped_table = np.zeros((500, 1000, 3), dtype=np.uint8)
        balls        = []


    cv2.imwrite(debug_path, debug_image)
    cv2.imwrite(mask_path, mask)
    cv2.imwrite(warped_path, warped_table)

    if top_view_dir is not None:
        ensure_dir(top_view_dir)
        top_view_path = os.path.join(top_view_dir, f"{name}.jpg")
        cv2.imwrite(top_view_path, warped_table)

    return {
        "image_path": image_path,
        "num_balls":  len(balls),
        "balls":      balls
    }

def clean_warped_table_edges(warped_img, rail_width_px=40):
    """Clean the borders of a warped table image for top-view debugging."""
    h, w = warped_img.shape[:2]
    debug_viz = warped_img.copy()
    
    hsv = cv2.cvtColor(warped_img, cv2.COLOR_BGR2HSV)
    lower_blue = np.array([90, 80, 20])  
    upper_blue = np.array([130, 255, 255])
    cloth_mask = cv2.inRange(hsv, lower_blue, upper_blue)

    kernel_clean = np.ones((15, 15), np.uint8)
    cloth_mask = cv2.morphologyEx(cloth_mask, cv2.MORPH_CLOSE, kernel_clean)
    cloth_mask = cv2.morphologyEx(cloth_mask, cv2.MORPH_OPEN, kernel_clean)

    contours, _ = cv2.findContours(cloth_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return warped_img, None
    main_cloth_contour = max(contours, key=cv2.contourArea)
    
    inner_limit_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(inner_limit_mask, [main_cloth_contour], -1, 255, -1)
    
    kernel_dilate = np.ones((rail_width_px, rail_width_px), np.uint8)
    outer_limit_mask = cv2.dilate(inner_limit_mask, kernel_dilate, iterations=1)
    
    true_search_zone_mask = cv2.bitwise_not(inner_limit_mask)
    true_search_zone_mask = cv2.bitwise_and(true_search_zone_mask, outer_limit_mask)

    debug_overlay_zone = warped_img.copy()
    debug_overlay_zone[true_search_zone_mask == 255] = [255, 0, 255] # Search area magenta

    gray_img = cv2.cvtColor(warped_img, cv2.COLOR_BGR2GRAY)
    blurred_gray = cv2.GaussianBlur(gray_img, (5, 5), 0)
    
    edges_full = cv2.Canny(blurred_gray, 30, 100)
    
    relevant_edges_mask = cv2.bitwise_and(edges_full, true_search_zone_mask)
    
    relevant_edges_mask = cv2.dilate(relevant_edges_mask, np.ones((3,3), np.uint8), iterations=1)

    debug_overlay_edges = warped_img.copy()
    debug_overlay_edges[relevant_edges_mask == 255] = [0, 255, 0] # Edges green

    contours_edges, _ = cv2.findContours(relevant_edges_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours_edges:
        peri = cv2.arcLength(main_cloth_contour, True)
        approx_quad = cv2.approxPolyDP(main_cloth_contour, 0.02 * peri, True)
        final_boundary = np.argwhere(outer_limit_mask == 255).astype(np.float32)[:, [1, 0]]
        final_hull = cv2.convexHull(final_boundary).astype(np.int32)
    else:
        all_edge_points = np.concatenate(contours_edges)
        
        final_hull = cv2.convexHull(all_edge_points)

    final_boundary_viz = warped_img.copy()
    cv2.drawContours(final_boundary_viz, [final_hull], -1, (0, 0, 255), 3) # Boundary red

    table_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(table_mask, [final_hull], -1, 255, -1) # Fill boundary
    
    cleaned_table = cv2.bitwise_and(warped_img, warped_img, mask=table_mask)
    
    cleaned_table[table_mask == 0] = [30, 30, 30]

    top_row = np.hstack((warped_img, debug_overlay_zone))
    bottom_row = np.hstack((debug_overlay_edges, final_boundary_viz))
    full_debug_viz = np.vstack((top_row, bottom_row))
    
    
    warped_labeled = warped_img.copy()
    cv2.putText(warped_labeled, "INPUT (Warped)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    zone_labeled = debug_overlay_zone.copy()
    cv2.putText(zone_labeled, "1. RAIL SEARCH ZONE (Magenta)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    edges_labeled = debug_overlay_edges.copy()
    cv2.putText(edges_labeled, "2. RELEVANT EDGES (Green)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    hull_labeled = final_boundary_viz.copy()
    cv2.putText(hull_labeled, "3. FINAL PERIMETER (Red)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    structured_debug = np.vstack((np.hstack((warped_labeled, zone_labeled)), np.hstack((edges_labeled, hull_labeled))))

    return cleaned_table, structured_debug

def task_json_main():
    """Run the original JSON-based task entrypoint."""
    input_json = "example_json/input.json"
    output_json = "output/output.json"
    debug_dir = "output/debug"

    ensure_dir("output")
    ensure_dir(debug_dir)

    try:
        image_paths = load_input(input_json)
    except FileNotFoundError:
        print(f"Warning: file {input_json} was not found.")
        return

    results = []

    for path in image_paths:
        print("Processing:", path)

        try:
            res = process_image(path, debug_dir,                        
                           felt_h_margin  = FELT_H_MARGIN,
                           felt_s_margin  = FELT_S_MARGIN,
                           felt_v_margin  = FELT_V_MARGIN,
                           dark_s_max     = DARK_S_MAX,
                           dark_v_max     = DARK_V_MAX,
                           erode_table    = ERODE_TABLE,
                           morph_kernel   = MORPH_KERNEL,
                           area_min       = AREA_MIN,
                           area_max       = AREA_MAX,
                           circularity_min= CIRCULARITY_MIN,
                           aspect_min     = ASPECT_MIN,
                           aspect_max     = ASPECT_MAX)
            results.append(res)

        except Exception as e:
            print("Error:", e)

            results.append({
                "image_path": path,
                "num_balls": 0,
                "balls": []
            })

    with open(output_json, "w") as f:
        json.dump(results, f, indent=4)




# ---------------------------------------------------------------------------
# Number classification and final CLI
# Source: ball_number_detect.py
# ---------------------------------------------------------------------------

import argparse
import json
import math
import os

import cv2
import numpy as np

DEFAULT_INPUT_JSON = "example_json/input.json"
DEFAULT_DEBUG_DIR = "output/debug"
DEFAULT_OUTPUT_JSON = "output/output.json"
DEFAULT_TOP_VIEW_DIR = "output/top_views"
DEFAULT_COLOR_PROTOTYPES_JSON = "output/color_hist_prototypes.json"
FAMILY_FEATURE_NAMES = [
    "c22_low",
    "c22_high",
    "c22_bright",
    "c30_low",
    "c30_high",
    "c30_bright",
    "c42_low",
    "c42_high",
    "c42_bright",
    "r30_48_low",
    "r30_48_high",
    "r30_48_bright",
    "c30_meds",
    "c30_medv",
    "channel_range",
]
FAMILY_LDA_WEIGHTS = {
    "Cue": np.array(
        [
            -3.9076756622,
            16.6246217367,
            -9.1959333806,
            16.1590502069,
            -5.6415672963,
            -12.1328071304,
            18.8023635755,
            -53.0464091632,
            -30.3371737021,
            18.8153899862,
            45.0507148076,
            28.2057563285,
            0.4253355856,
            0.6484519637,
            -0.4275366772,
        ],
        dtype=np.float32,
    ),
    "Black": np.array(
        [
            4.9780410565,
            2.5873798025,
            -14.0781540866,
            8.0286445497,
            -0.7622869675,
            -9.5859602333,
            -1.6954376511,
            -20.1044312259,
            -13.4707262907,
            23.9743006655,
            30.4362103410,
            3.2559337696,
            0.3447652102,
            0.4603886212,
            -0.3215148206,
        ],
        dtype=np.float32,
    ),
    "Solid": np.array(
        [
            -4.8308753856,
            0.3523212126,
            -31.2869513087,
            11.3244009446,
            6.6754355259,
            -20.7996362237,
            2.6164229441,
            -14.6001134926,
            -25.7686374859,
            14.0976565187,
            19.9168335569,
            1.9301560858,
            0.3052374476,
            0.7627728304,
            -0.3324032989,
        ],
        dtype=np.float32,
    ),
    "Striped": np.array(
        [
            -9.7028938834,
            5.9281930916,
            -22.7919317798,
            12.5278593780,
            -0.1795422709,
            -18.0975975367,
            11.2291530594,
            -29.9607710540,
            -29.1813647532,
            15.4706360343,
            30.2857466202,
            13.0362602588,
            0.3505435008,
            0.7446814241,
            -0.3837819996,
        ],
        dtype=np.float32,
    ),
}
FAMILY_LDA_BIASES = {
    "Cue": -82.0470848964,
    "Black": -44.2729515889,
    "Solid": -56.88313814336631,
    "Striped": -61.31904448203599,
}
SOLID_STRIPED_MEAN = np.array(
    [
        0.2497136504,
        0.5266668835,
        0.4092378158,
        0.2515702343,
        0.5063423612,
        0.3894921355,
        0.2619533644,
        0.4557383767,
        0.3535322610,
        0.2595639981,
        0.4158499723,
        0.3224120362,
        137.0696378830,
        151.3133704735,
        81.2395543175,
    ],
    dtype=np.float32,
)
SOLID_STRIPED_SCALE = np.array(
    [
        0.3062235632,
        0.3776855404,
        0.3396191259,
        0.2745690972,
        0.3352727050,
        0.2961127079,
        0.2239126324,
        0.2584527440,
        0.2358602547,
        0.1678555732,
        0.2289964610,
        0.1811629558,
        51.9732832334,
        45.7393607832,
        46.1554657093,
    ],
    dtype=np.float32,
)
SOLID_STRIPED_WEIGHTS = np.array(
    [
        -0.1841468753,
        0.7117309287,
        0.5291822727,
        0.2191524951,
        -0.4787241095,
        0.3084287571,
        0.0374828002,
        -1.0965210246,
        -0.1517397182,
        0.3704778544,
        0.8541019853,
        0.3723261852,
        0.3499338283,
        -0.2811124579,
        -0.3909196026,
    ],
    dtype=np.float32,
)
BLACK_GUARD_DARK_RATIO = 0.5066903037626505
BLACK_GUARD_MEDIAN_V = 92.82339536027884
BLACK_GUARD_CHANNEL_RANGE = 35.0
BLACK_GUARD_CORE_BRIGHT = 0.05
BLACK_GUARD_MEDIAN_S = 120.0
CUE_GUARD_MEDIAN_V = 168.92608957672857
CUE_GUARD_MEDIAN_S = 95.0
CUE_GUARD_HIGH_SAT = 0.04
CUE_GUARD_CHANNEL_RANGE = 60.0
CUE_GUARD_BRIGHT_RATIO = 0.70
SOLID_STRIPED_DISAGREE_SCORE = 0.04
SOLID_STRIPED_OVERRIDE_CONFIDENCE = 0.50
SOLID_STRIPED_OVERRIDE_SCORE = 0.19415529205790605

IDEAL_HIST_STD_DEV = 27.205580956104885
RED_MAROON_VALUE_SPLIT = 95.34020135058336
UNIQUE_NUMBER_MIN_SCORE = 0.00
UNIQUE_NUMBER_ASSIGN_BONUS = 0.02
GEOMETRY_AREA_LOG_SIGMA = 0.55
GEOMETRY_ASPECT_SIGMA = 0.35
SPECIAL_FAMILY_SCORE_WEIGHT = 0.65
SPECIAL_GEOMETRY_SCORE_WEIGHT = 0.35
FAMILY_ASSIGN_FAMILY_WEIGHT = 0.14
FAMILY_ASSIGN_GEOMETRY_WEIGHT = 0.24
EXTRA_SPECIAL_ALT_SS_CONFIDENCE = 0.74
EXTRA_SPECIAL_ALT_COLOR_CONFIDENCE = 0.78
EXTRA_SPECIAL_ALT_MARGIN = 0.10
EXTRA_SPECIAL_MIN_GEOMETRY = 0.55
BALL_TYPE_BY_NUMBER = {
    0: "Cue",
    8: "Black",
}
SOLID_NUMBER_BY_COLOR = {
    "yellow": 1,
    "blue": 2,
    "red": 3,
    "purple": 4,
    "orange": 5,
    "green": 6,
    "maroon": 7,
}
CANONICAL_HUES = {
    "orange": 12.0,
    "yellow": 28.0,
    "green": 70.0,
    "blue": 104.0,
    "purple": 138.0,
}

HIST_CORREL_WEIGHT = 0.26202637720123567
HIST_INTERSECT_WEIGHT = 1.0 - HIST_CORREL_WEIGHT
PROTOTYPE_CORREL_WEIGHT = 0.55
PROTOTYPE_INTERSECT_WEIGHT = 0.45


def ensure_dir(path):
    """Create a directory if it does not already exist."""
    os.makedirs(path, exist_ok=True)


def collect_images(inputs):
    """Collect supported image files from paths or folders."""
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    if not inputs:
        inputs = ["new"]

    image_paths = []
    for item in inputs:
        if os.path.isdir(item):
            image_paths.extend(
                os.path.join(item, name)
                for name in sorted(os.listdir(item))
                if name.lower().endswith(exts)
            )
        elif os.path.isfile(item):
            image_paths.append(item)

    return image_paths


def extract_circle_mask(shape, radius_scale):
    """Create a circular mask centered in a ball ROI."""
    h, w = shape[:2]
    yy, xx = np.ogrid[:h, :w]
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    radius = max(1.0, min(h, w) * radius_scale)
    return ((xx - cx) ** 2 + (yy - cy) ** 2) <= radius ** 2


def extract_ring_mask(shape, inner_scale, outer_scale):
    """Create a ring mask between two radii in a ball ROI."""
    return extract_circle_mask(shape, outer_scale) & (~extract_circle_mask(shape, inner_scale))


def hue_distance(a, b):
    """Compute circular distance between two HSV hue values."""
    diff = abs(float(a) - float(b))
    return min(diff, 180.0 - diff)


def clamp01(value):
    """Clamp a numeric value to the [0, 1] interval."""
    return float(max(0.0, min(1.0, value)))


def summarize_masked_region(hsv, mask):
    """Compute HSV and brightness statistics inside a mask."""
    pixels_hsv = hsv[mask].astype(np.float32)
    if len(pixels_hsv) == 0:
        return None

    hue = pixels_hsv[:, 0]
    sat = pixels_hsv[:, 1]
    val = pixels_hsv[:, 2]
    
    colored = (sat > 85) & (val > 45)
    colored_hues = hue[colored]
    
    hist = None
    if colored.sum() > 0:
        hist = np.zeros((180, 1), dtype=np.float32)
        np.add.at(hist, colored_hues.astype(np.int32), 1)
        cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)

    return {
        "low": float(((sat < 80) & (val > 80)).mean()),
        "high": float((sat > 140).mean()),
        "bright": float((val > 165).mean()),
        "dark": float((val < 70).mean()),
        "meds": float(np.median(sat)),
        "medv": float(np.median(val)),
        "stds": float(np.std(sat)),
        "stdv": float(np.std(val)),
        "median_h": float(np.median(colored_hues)) if len(colored_hues) else None,
        "colored_count": int(colored.sum()),
        "hue_hist": hist # Guardamos o histograma para comparar mais tarde!
    }


def pick_representative_hue_and_hist(region_data):
    """Choose the representative hue and histogram for saturated pixels."""
    best_fallback = None
    for prefix in ("r30_48", "r22_42", "c42", "c30", "c22"):
        region = region_data.get(prefix)
        if not region or region["median_h"] is None:
            continue
        if region["colored_count"] >= 8:
            return region["median_h"], region["hue_hist"], region["medv"]
        if best_fallback is None or region["colored_count"] > best_fallback[0]:
            best_fallback = (region["colored_count"], region["median_h"], region["hue_hist"], region["medv"])
            
    if best_fallback is None:
        return None, None, None
    return best_fallback[1], best_fallback[2], best_fallback[3]


def summarize_ball_roi(roi):
    """Extract handcrafted color and brightness features from a ball crop."""
    if roi.size == 0:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)  # LAB color space
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 120)  # Edge cue for striped vs solid reasoning

    region_data = {}
    masks = {
        "c22": extract_circle_mask(roi.shape, 0.22),
        "c30": extract_circle_mask(roi.shape, 0.30),
        "c42": extract_circle_mask(roi.shape, 0.42),
        "r22_42": extract_ring_mask(roi.shape, 0.22, 0.42),
        "r30_48": extract_ring_mask(roi.shape, 0.30, 0.48),
    }

    for prefix, mask in masks.items():
        region = summarize_masked_region(hsv, mask)
        if region is not None:
            region_data[prefix] = region

    core_region = region_data.get("c30")
    if core_region is None:
        return None

    core_pixels_bgr = roi[masks["c30"]].astype(np.float32)
    median_bgr = np.median(core_pixels_bgr, axis=0)
    
    core_pixels_lab = lab[masks["c30"]].astype(np.float32)
    median_lab = np.median(core_pixels_lab, axis=0) if len(core_pixels_lab) > 0 else np.array([0, 128, 128])
    edge_density_r30_48 = float(edges[masks["r30_48"]].mean() / 255.0) if masks["r30_48"].sum() > 0 else 0.0

    median_h, hue_hist, hist_v = pick_representative_hue_and_hist(region_data)

    summary = {
        "low_sat_ratio": core_region["low"],
        "high_sat_ratio": core_region["high"],
        "bright_ratio": core_region["bright"],
        "dark_ratio": core_region["dark"],
        "median_s": core_region["meds"],
        "median_v": core_region["medv"],
        "median_h": median_h,
        "hue_hist": hue_hist, 
        "hist_v": hist_v,     
        "channel_range": float(median_bgr.max() - median_bgr.min()),
        "median_bgr": median_bgr,
        "median_lab_a": float(median_lab[1]),
        "median_lab_b": float(median_lab[2]),
        "edge_density": edge_density_r30_48,
    }

    for prefix, region in region_data.items():
        for suffix in ("low", "high", "bright", "dark", "meds", "medv", "stds", "stdv"):
            summary[f"{prefix}_{suffix}"] = region[suffix]
        summary[f"{prefix}_colored_count"] = region["colored_count"]
        summary[f"{prefix}_median_h"] = region["median_h"]

    return summary



def create_ideal_hist(target_hue):
    """Create an idealized hue histogram around a canonical ball color."""
    ideal = np.zeros((180, 1), dtype=np.float32)
    for i in range(180):
        dist = min(abs(i - target_hue), 180 - abs(i - target_hue))
        ideal[i] = math.exp(- (dist ** 2) / (2 * (IDEAL_HIST_STD_DEV ** 2)))
    cv2.normalize(ideal, ideal, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return ideal


def normalize_hist(hist):
    """Normalize a histogram so it sums to one."""
    if hist is None:
        return None
    hist = np.asarray(hist, dtype=np.float32).reshape(-1, 1)
    if hist.shape[0] != 180:
        return None
    if float(hist.max()) <= 0.0:
        return None
    hist = hist.copy()
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def load_color_prototypes(prototypes_path=DEFAULT_COLOR_PROTOTYPES_JSON):
    """Load color prototype histograms from JSON if available."""
    if not prototypes_path or not os.path.isfile(prototypes_path):
        return {}

    try:
        with open(prototypes_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return {}

    prototypes = {}
    for color_name, value in raw.items():
        if color_name not in SOLID_NUMBER_BY_COLOR:
            continue

        hist_list = value if isinstance(value, list) else [value]
        normalized = []
        for hist in hist_list:
            normalized_hist = normalize_hist(hist)
            if normalized_hist is not None:
                normalized.append(normalized_hist)

        if normalized:
            prototypes[color_name] = normalized

    return prototypes


IDEAL_HISTS = {color: create_ideal_hist(hue) for color, hue in CANONICAL_HUES.items()}
IDEAL_HISTS["red"] = create_ideal_hist(0.0)
IDEAL_HISTS["maroon"] = create_ideal_hist(170.0)
COLOR_PROTOTYPES = load_color_prototypes()


def score_ball_color_candidates(features):
    """Score each possible ball color for a crop using hue evidence."""
    scores = {color: 0.0 for color in SOLID_NUMBER_BY_COLOR}
    if features is None or features.get("hue_hist") is None:
        return scores

    hist = normalize_hist(features["hue_hist"])
    if hist is None:
        return scores

    value = float(features.get("hist_v", features["median_v"]))

    for color in SOLID_NUMBER_BY_COLOR:
        prototypes = COLOR_PROTOTYPES.get(color, [])

        if prototypes:
            prototype_scores = []
            for prototype_hist in prototypes:
                corr_score = cv2.compareHist(hist, prototype_hist, cv2.HISTCMP_CORREL)
                corr_score = max(0.0, float(corr_score))

                inter_score = cv2.compareHist(hist, prototype_hist, cv2.HISTCMP_INTERSECT)
                inter_score = max(0.0, float(inter_score))

                prototype_scores.append(
                    PROTOTYPE_CORREL_WEIGHT * corr_score + PROTOTYPE_INTERSECT_WEIGHT * inter_score
                )

            score = max(prototype_scores) if prototype_scores else 0.0
        else:
            ideal_hist = IDEAL_HISTS[color]
            corr_score = cv2.compareHist(hist, ideal_hist, cv2.HISTCMP_CORREL)
            corr_score = max(0.0, float(corr_score))

            inter_score = cv2.compareHist(hist, ideal_hist, cv2.HISTCMP_INTERSECT)
            inter_score = max(0.0, float(inter_score))

            score = HIST_CORREL_WEIGHT * corr_score + HIST_INTERSECT_WEIGHT * inter_score

        if color == "red":
            score *= clamp01(0.60 + 0.40 * clamp01((value - RED_MAROON_VALUE_SPLIT) / 60.0))
        elif color == "maroon":
            score *= clamp01(0.60 + 0.40 * clamp01((RED_MAROON_VALUE_SPLIT - value) / 60.0))

        scores[color] = float(score)

    return scores

def classify_ball_color(features):
    """Return the best color label and confidence for a ball crop."""
    scores = score_ball_color_candidates(features)
    if not scores or max(scores.values()) == 0.0:
        return None, 0.0
        
    best_color = max(scores, key=scores.get)
    confidence = scores[best_color]
    
    return best_color, min(1.0, float(confidence))


def classify_ball_family(features):
    """Classify a crop as cue, black, solid, or striped."""
    if features is None:
        return "Unknown", 0.0

    core_bright = float(features.get("c30_bright", features.get("bright_ratio", 0.0)))

    if (
        features["low_sat_ratio"] >= 0.88
        and features["high_sat_ratio"] <= 0.05
        and features["bright_ratio"] >= 0.65
    ):
        confidence = min(1.0, 0.45 * features["low_sat_ratio"] + 0.55 * features["bright_ratio"])
        return "Cue", float(confidence)

    if (
        features["median_v"] >= CUE_GUARD_MEDIAN_V
        and features["median_s"] <= CUE_GUARD_MEDIAN_S
        and features["high_sat_ratio"] <= CUE_GUARD_HIGH_SAT
        and features["channel_range"] >= CUE_GUARD_CHANNEL_RANGE
        and features["bright_ratio"] >= CUE_GUARD_BRIGHT_RATIO
    ):
        confidence = min(
            1.0,
            0.30 * min(1.0, features["bright_ratio"])
            + 0.25 * min(1.0, features["median_v"] / 255.0)
            + 0.20 * max(0.0, 1.0 - features["median_s"] / CUE_GUARD_MEDIAN_S)
            + 0.15 * min(1.0, features["channel_range"] / 90.0)
            + 0.10,
        )
        return "Cue", float(confidence)

    if (
        features["dark_ratio"] >= 0.70
        and features["median_v"] <= 70
        and features["channel_range"] <= 65
    ):
        confidence = min(
            1.0,
            0.45 * features["dark_ratio"] + 0.30 * (1.0 - features["channel_range"] / 65.0) + 0.25,
        )
        return "Black", float(confidence)

    if (
        features["dark_ratio"] >= BLACK_GUARD_DARK_RATIO
        and features["median_v"] <= BLACK_GUARD_MEDIAN_V
        and features["channel_range"] <= BLACK_GUARD_CHANNEL_RANGE
        and core_bright <= BLACK_GUARD_CORE_BRIGHT
        and features["median_s"] <= BLACK_GUARD_MEDIAN_S
    ):
        confidence = min(
            1.0,
            0.35 * features["dark_ratio"]
            + 0.30 * (1.0 - features["median_v"] / BLACK_GUARD_MEDIAN_V)
            + 0.20 * (1.0 - features["channel_range"] / BLACK_GUARD_CHANNEL_RANGE)
            + 0.15,
        )
        return "Black", float(confidence)

    feature_vector = np.array(
        [float(features.get(name, 0.0)) for name in FAMILY_FEATURE_NAMES],
        dtype=np.float32,
    )
    scores = {
        family: float(np.dot(weights, feature_vector) + FAMILY_LDA_BIASES[family])
        for family, weights in FAMILY_LDA_WEIGHTS.items()
    }
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    family = ranked[0][0]
    score_values = np.array([item[1] for item in ranked], dtype=np.float32)
    score_values -= score_values.max()
    probabilities = np.exp(score_values / 6.0)
    probabilities /= probabilities.sum()
    confidence = float(probabilities[0])

    solid_striped_family, solid_striped_confidence, solid_striped_score = classify_solid_striped(features)

    if family in ("Solid", "Striped"):
        if solid_striped_family == family:
            return family, max(confidence, solid_striped_confidence)
        if abs(solid_striped_score) < SOLID_STRIPED_DISAGREE_SCORE:
            return family, confidence
        return solid_striped_family, solid_striped_confidence

    if confidence <= SOLID_STRIPED_OVERRIDE_CONFIDENCE and abs(solid_striped_score) >= SOLID_STRIPED_OVERRIDE_SCORE:
        return solid_striped_family, solid_striped_confidence

    return family, confidence


def classify_solid_striped(features):
    """Score whether a colored ball is solid or striped."""
    feature_vector = np.array(
        [float(features.get(name, 0.0)) for name in FAMILY_FEATURE_NAMES],
        dtype=np.float32,
    )
    standardized = (feature_vector - SOLID_STRIPED_MEAN) / SOLID_STRIPED_SCALE
    score = float(np.dot(standardized, SOLID_STRIPED_WEIGHTS))
    family = "Striped" if score >= 0.0 else "Solid"
    confidence = float(1.0 / (1.0 + np.exp(-abs(score))))
    
    global STRIPED_EDGE_THRESHOLD
    global SOLID_EDGE_THRESHOLD

    edge_dens = features.get("edge_density", 0.0)
    
    # Strong edge density usually indicates a striped ball.
    if edge_dens > STRIPED_EDGE_THRESHOLD:
        return "Striped", min(1.0, confidence + 0.3), score + 2.0
    # Very smooth crops are more likely to be solid balls.
    elif edge_dens < SOLID_EDGE_THRESHOLD:
        return "Solid", min(1.0, confidence + 0.3), score - 2.0

    return family, confidence, score

def family_and_color_to_number(family, color_name):
    """Convert a predicted family and color into a pool-ball number."""
    if family == "Cue":
        return 0
    if family == "Black":
        return 8
    if family not in ("Solid", "Striped") or color_name not in SOLID_NUMBER_BY_COLOR:
        return None

    base_number = SOLID_NUMBER_BY_COLOR[color_name]
    return base_number if family == "Solid" else base_number + 8


def update_prediction_confidence(prediction):
    """Refresh a prediction confidence after consistency changes."""
    family_conf = float(prediction.get("family_confidence", 0.0))
    color_conf = float(prediction.get("color_confidence", 0.0))
    prediction["confidence"] = round(float(max(0.0, min(1.0, 0.6 * family_conf + 0.4 * color_conf))), 3)


def compute_geometry_score(prediction, median_area):
    """Score how ball-like a detection is from geometry."""
    width = max(1.0, float(prediction.get("w", 1.0)))
    height = max(1.0, float(prediction.get("h", 1.0)))
    area = width * height
    aspect = max(width, height) / max(1.0, min(width, height))
    area_ratio = area / max(1.0, float(median_area))

    area_score = math.exp(-((math.log(area_ratio) / GEOMETRY_AREA_LOG_SIGMA) ** 2))
    aspect_score = math.exp(-(((aspect - 1.0) / GEOMETRY_ASPECT_SIGMA) ** 2))
    return float(0.55 * aspect_score + 0.45 * area_score)


def prepare_prediction_geometry(predictions):
    """Attach normalized geometric features used by the consistency pass."""
    if not predictions:
        return

    areas = [max(1.0, float(pred.get("w", 1.0)) * float(pred.get("h", 1.0))) for pred in predictions]
    median_area = float(np.median(areas)) if areas else 1.0

    for prediction in predictions:
        prediction["_geometry_score"] = round(compute_geometry_score(prediction, median_area), 3)


def assign_special_number(predictions, family, number):
    """Assign cue or black to the strongest special-ball candidate."""
    indices = [i for i, pred in enumerate(predictions) if pred["family"] == family]
    if not indices:
        return []

    def special_score(index):
        """Run the special_score helper used by the pipeline."""
        prediction = predictions[index]
        family_conf = float(prediction.get("family_confidence", 0.0))
        geometry_conf = float(prediction.get("_geometry_score", 0.0))
        return SPECIAL_FAMILY_SCORE_WEIGHT * family_conf + SPECIAL_GEOMETRY_SCORE_WEIGHT * geometry_conf

    best_idx = max(indices, key=special_score)
    extra_indices = []
    for idx in indices:
        predictions[idx]["color"] = family.lower()
        predictions[idx]["color_confidence"] = predictions[idx]["family_confidence"]
        predictions[idx]["number"] = number if idx == best_idx else None
        update_prediction_confidence(predictions[idx])
        if idx != best_idx:
            extra_indices.append(idx)

    return extra_indices


def maybe_reclassify_extra_special(predictions, idx):
    """Reclassify extra cue/black candidates when color evidence is stronger."""
    prediction = predictions[idx]
    features = prediction.get("_features")
    if features is None:
        return False

    solid_striped_family, solid_striped_confidence, _ = classify_solid_striped(features)
    color_scores = score_ball_color_candidates(features)
    best_color = max(color_scores, key=color_scores.get)
    best_color_score = float(color_scores[best_color])
    geometry_score = float(prediction.get("_geometry_score", 0.0))
    family_confidence = float(prediction.get("family_confidence", 0.0))

    if solid_striped_confidence < EXTRA_SPECIAL_ALT_SS_CONFIDENCE:
        return False
    if best_color_score < EXTRA_SPECIAL_ALT_COLOR_CONFIDENCE:
        return False
    if geometry_score < EXTRA_SPECIAL_MIN_GEOMETRY:
        return False
    if solid_striped_confidence - family_confidence < EXTRA_SPECIAL_ALT_MARGIN:
        return False

    prediction["family"] = solid_striped_family
    prediction["family_confidence"] = round(float(solid_striped_confidence), 3)
    prediction["color"] = best_color
    prediction["color_confidence"] = round(best_color_score, 3)
    prediction["number"] = family_and_color_to_number(solid_striped_family, best_color)
    update_prediction_confidence(prediction)
    return True


def assign_family_numbers(predictions, family):
    """Assign unique solid or striped numbers with dynamic programming."""
    indices = [i for i, pred in enumerate(predictions) if pred["family"] == family]
    if not indices:
        return

    colors = list(SOLID_NUMBER_BY_COLOR.keys())
    color_scores = [score_ball_color_candidates(predictions[idx].get("_features")) for idx in indices]
    mask_count = 1 << len(colors)
    neg_inf = -1e9
    dp = [[neg_inf] * mask_count for _ in range(len(indices) + 1)]
    parent = [[None] * mask_count for _ in range(len(indices) + 1)]
    dp[0][0] = 0.0

    for row_idx in range(len(indices)):
        for mask in range(mask_count):
            current = dp[row_idx][mask]
            if current <= neg_inf / 2:
                continue

            if current > dp[row_idx + 1][mask]:
                dp[row_idx + 1][mask] = current
                parent[row_idx + 1][mask] = (mask, None)

            for color_idx, color_name in enumerate(colors):
                if mask & (1 << color_idx):
                    continue
                score = float(color_scores[row_idx].get(color_name, 0.0))
                if score < UNIQUE_NUMBER_MIN_SCORE:
                    continue

                next_mask = mask | (1 << color_idx)
                family_conf = float(predictions[indices[row_idx]].get("family_confidence", 0.0))
                geometry_conf = float(predictions[indices[row_idx]].get("_geometry_score", 0.0))
                candidate = (
                    current
                    + score
                    + UNIQUE_NUMBER_ASSIGN_BONUS
                    + FAMILY_ASSIGN_FAMILY_WEIGHT * family_conf
                    + FAMILY_ASSIGN_GEOMETRY_WEIGHT * geometry_conf
                )
                if candidate > dp[row_idx + 1][next_mask]:
                    dp[row_idx + 1][next_mask] = candidate
                    parent[row_idx + 1][next_mask] = (mask, color_idx)

    best_mask = max(range(mask_count), key=lambda mask: dp[len(indices)][mask])
    assigned = {}
    mask = best_mask
    for row_idx in range(len(indices), 0, -1):
        prev = parent[row_idx][mask]
        if prev is None:
            continue
        prev_mask, color_idx = prev
        if color_idx is not None:
            assigned[row_idx - 1] = colors[color_idx]
        mask = prev_mask

    for row_idx, pred_idx in enumerate(indices):
        color_name = assigned.get(row_idx)
        if color_name is None:
            predictions[pred_idx]["number"] = None
            update_prediction_confidence(predictions[pred_idx])
            continue

        color_conf = float(color_scores[row_idx].get(color_name, 0.0))
        predictions[pred_idx]["color"] = color_name
        predictions[pred_idx]["color_confidence"] = round(color_conf, 3)
        predictions[pred_idx]["number"] = family_and_color_to_number(family, color_name)
        update_prediction_confidence(predictions[pred_idx])


def apply_number_consistency(predictions):
    """Apply global constraints so final ball numbers stay consistent."""
    prepare_prediction_geometry(predictions)

    extra_indices = []
    extra_indices.extend(assign_special_number(predictions, "Cue", 0))
    extra_indices.extend(assign_special_number(predictions, "Black", 8))

    for idx in extra_indices:
        maybe_reclassify_extra_special(predictions, idx)

    assign_family_numbers(predictions, "Solid")
    assign_family_numbers(predictions, "Striped")


def classify_ball_number(roi):
    """Classify a single detected ball crop into family, color, and number."""
    features = summarize_ball_roi(roi)
    family, family_conf = classify_ball_family(features)

    if family in ("Cue", "Black"):
        number = family_and_color_to_number(family, None)
        color_name = family.lower()
        color_conf = family_conf
    else:
        color_name, color_conf = classify_ball_color(features)
        number = family_and_color_to_number(family, color_name)

    confidence = float(max(0.0, min(1.0, 0.6 * family_conf + 0.4 * color_conf)))
    return {
        "family": family,
        "family_confidence": round(float(family_conf), 3),
        "color": color_name,
        "color_confidence": round(float(color_conf), 3),
        "number": number,
        "confidence": round(confidence, 3),
        "features": features,
    }


def crop_ball_roi(image, ball, padding=2):
    """Crop a detection box from the image while clipping to image bounds."""
    h, w = image.shape[:2]
    x1 = max(0, int(ball["x"]) - padding)
    y1 = max(0, int(ball["y"]) - padding)
    x2 = min(w, int(ball["x"] + ball["w"]) + padding)
    y2 = min(h, int(ball["y"] + ball["h"]) + padding)
    return image[y1:y2, x1:x2]


def draw_predictions(image, predictions):
    """Draw final boxes, numbers, and confidence labels on an image."""
    debug = image.copy()
    for pred in predictions:
        x = int(pred["x"])
        y = int(pred["y"])
        w = int(pred["w"])
        h = int(pred["h"])
        number = pred["number"]
        label = pred["family"]
        if number is not None and pred.get("color_confidence", pred["confidence"]) >= 0.35:
            label = f"{pred['family']} #{number}"
        if pred["family"] == "Cue":
            color = (255, 255, 255)
        elif pred["family"] == "Black":
            color = (30, 30, 30)
        elif pred["family"] == "Striped":
            color = (0, 255, 255)
        else:
            color = (0, 255, 0)

        cv2.rectangle(debug, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            debug,
            f"{label}:{pred['family']}",
            (x, max(15, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            2,
        )
    return debug


def detect_ball_numbers(image_path, debug_dir=DEFAULT_DEBUG_DIR, top_view_dir=None):
    """Run localization and number classification for one image."""
    ensure_dir(debug_dir)

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")

    base = os.path.basename(image_path)
    name, ext = os.path.splitext(base)
    if ext == "":
        ext = ".png"

    detection = process_image(
        image_path,
        debug_dir,
        felt_h_margin=FELT_H_MARGIN,
        felt_s_margin=FELT_S_MARGIN,
        felt_v_margin=FELT_V_MARGIN,
        dark_s_max=DARK_S_MAX,
        dark_v_max=DARK_V_MAX,
        erode_table=ERODE_TABLE,
        morph_kernel=MORPH_KERNEL,
        area_min=AREA_MIN,
        area_max=AREA_MAX,
        circularity_min=CIRCULARITY_MIN,
        aspect_min=ASPECT_MIN,
        aspect_max=ASPECT_MAX,
        top_view_dir=top_view_dir,
    )

    predictions = []
    for idx, ball in enumerate(detection["balls"], start=1):
        roi = crop_ball_roi(image, ball)
        cls = classify_ball_number(roi)
        predictions.append(
            {
                "id": idx,
                "x": int(ball["x"]),
                "y": int(ball["y"]),
                "w": int(ball["w"]),
                "h": int(ball["h"]),
                "cx": int(ball["cx"]),
                "cy": int(ball["cy"]),
                "family": cls["family"],
                "family_confidence": cls["family_confidence"],
                "color": cls["color"],
                "color_confidence": cls["color_confidence"],
                "number": cls["number"],
                "confidence": cls["confidence"],
                "_features": cls["features"],
            }
        )

    apply_number_consistency(predictions)

    for pred in predictions:
        pred.pop("_features", None)
        pred.pop("_geometry_score", None)

    debug_image = draw_predictions(image, predictions)
    debug_path = os.path.join(debug_dir, f"{name}_numbers_debug{ext}")
    cv2.imwrite(debug_path, debug_image)

    return {
        "image_path": image_path,
        "num_balls": len(predictions),
        "balls": predictions,
    }


def to_submission_result(result, image_path):
    """Convert rich internal predictions to the strict submission JSON format."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")

    img_h, img_w = image.shape[:2]
    balls = []
    for ball in result["balls"]:
        x = float(ball["x"])
        y = float(ball["y"])
        bw = float(ball["w"])
        bh = float(ball["h"])
        number = ball.get("number")
        number = int(number) if number is not None else -1
        balls.append(
            {
                "number": number,
                "xmin": max(0.0, min(1.0, x / img_w)),
                "xmax": max(0.0, min(1.0, (x + bw) / img_w)),
                "ymin": max(0.0, min(1.0, y / img_h)),
                "ymax": max(0.0, min(1.0, (y + bh) / img_h)),
            }
        )

    return {
        "image_path": image_path.replace("\\", "/"),
        "num_balls": len(balls),
        "balls": balls,
    }


def load_coco_annotations(coco_json_path):
    """Load COCO annotations and index images, annotations, and categories."""
    with open(coco_json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    categories = {cat["id"]: cat["name"] for cat in coco["categories"]}
    images = {}
    for img in coco["images"]:
        original_name = img.get("extra", {}).get("name", img["file_name"])
        base_name = os.path.splitext(original_name)[0]
        images[base_name] = {
            "id": img["id"],
            "width": img["width"],
            "height": img["height"],
            "roboflow_filename": img["file_name"],
            "source": img.get("extra", {}).get("source", "unknown"),
        }

    annotations = {}
    for ann in coco["annotations"]:
        image_id = ann["image_id"]
        annotations.setdefault(image_id, []).append(
            {
                "bbox": [float(v) for v in ann["bbox"]],
                "category_id": ann["category_id"],
                "category_name": categories[ann["category_id"]],
            }
        )

    return images, annotations, categories


def get_gt_boxes_for_image(image_filename, coco_images, coco_annotations):
    """Return COCO annotations that correspond to one image filename."""
    fname_no_ext = os.path.splitext(image_filename)[0]
    if ".rf." in fname_no_ext:
        original_base = fname_no_ext.split(".rf.")[0].replace("_png", "")
    else:
        original_base = fname_no_ext.split("_")[0]

    if original_base not in coco_images:
        print(f"  [WARN] No COCO match for '{image_filename}' (looked for '{original_base}')")
        return []

    image_id = coco_images[original_base]["id"]
    return list(coco_annotations.get(image_id, []))


def get_image_source(image_filename, coco_images):
    """Return the dataset source tag ('extra.source') for an image, if any."""
    fname_no_ext = os.path.splitext(image_filename)[0]
    if ".rf." in fname_no_ext:
        original_base = fname_no_ext.split(".rf.")[0].replace("_png", "")
    else:
        original_base = fname_no_ext.split("_")[0]

    entry = coco_images.get(original_base)
    return entry["source"] if entry else "unknown"


def compute_iou(box_a, box_b):
    """Compute IoU between two boxes in [x, y, w, h] format."""
    box_a = [float(v) for v in box_a]
    box_b = [float(v) for v in box_b]

    ax1, ay1 = box_a[0], box_a[1]
    ax2, ay2 = box_a[0] + box_a[2], box_a[1] + box_a[3]
    bx1, by1 = box_b[0], box_b[1]
    bx2, by2 = box_b[0] + box_b[2], box_b[1] + box_b[3]

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    union_area = box_a[2] * box_a[3] + box_b[2] * box_b[3] - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def family_from_number(number):
    """Convert a predicted ball number to its family label."""
    if number == 0:
        return "Cue"
    if number == 8:
        return "Black"
    if number is None:
        return None
    if 1 <= number <= 7:
        return "Solid"
    if 9 <= number <= 15:
        return "Striped"
    return None


def match_predictions(predictions, gt_boxes_info, iou_threshold=0.3, require_family=False):
    """Greedily match predictions to ground truth boxes by IoU."""
    matched_gt = set()
    matched_pred = set()
    pairings = []

    pred_boxes = [[b["x"], b["y"], b["w"], b["h"]] for b in predictions]
    gt_boxes = [ann["bbox"] for ann in gt_boxes_info]

    for pred_index, pred_box in enumerate(pred_boxes):
        best_iou = 0.0
        best_gt_index = -1
        for gt_index, gt_box in enumerate(gt_boxes):
            if gt_index in matched_gt:
                continue
            if require_family and predictions[pred_index]["family"] != gt_boxes_info[gt_index]["category_name"]:
                continue
            iou = compute_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_index = gt_index
        if best_iou >= iou_threshold and best_gt_index != -1:
            matched_gt.add(best_gt_index)
            matched_pred.add(pred_index)
            pairings.append((pred_index, best_gt_index))

    return matched_pred, matched_gt, pairings


def save_number_eval_debug(image_path, predictions, gt_boxes_info, loc_matched_pred, fam_matched_pred, fam_matched_gt, out_path):
    """Save a debug overlay for number-derived family evaluation."""
    image = cv2.imread(image_path)
    if image is None:
        return

    debug = image.copy()
    for gt_index, ann in enumerate(gt_boxes_info):
        x, y, w, h = [int(float(v)) for v in ann["bbox"]]
        color = (0, 200, 0) if gt_index in fam_matched_gt else (0, 0, 255)
        cv2.rectangle(debug, (x, y), (x + w, y + h), color, 2)
        cv2.putText(debug, f"GT:{ann['category_name']}", (x, max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    for pred_index, pred in enumerate(predictions):
        x, y, w, h = int(pred["x"]), int(pred["y"]), int(pred["w"]), int(pred["h"])
        if pred_index in fam_matched_pred:
            color, prefix = (255, 128, 0), "TP"
        elif pred_index in loc_matched_pred:
            color, prefix = (255, 0, 255), "TYPE"
        else:
            color, prefix = (0, 255, 255), "FP"
        label = pred["number"] if pred["number"] is not None else "?"
        cv2.rectangle(debug, (x, y), (x + w, y + h), color, 2)
        cv2.putText(debug, f"{prefix}:{label}/{pred['family']}", (x, y + h + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    cv2.imwrite(out_path, debug)


def evaluate_number_image(image_path, gt_boxes_info, debug_dir, iou_threshold=0.3):
    """Evaluate one image using localization and number-derived family labels."""
    result = detect_ball_numbers(image_path, debug_dir)
    predictions = result["balls"]
    gt_boxes_info = [ann for ann in gt_boxes_info if ann["category_name"] in BALL_CATEGORIES]

    loc_matched_pred, loc_matched_gt, _ = match_predictions(predictions, gt_boxes_info, iou_threshold, require_family=False)
    fam_matched_pred, fam_matched_gt, _ = match_predictions(predictions, gt_boxes_info, iou_threshold, require_family=True)

    numbers = [p["number"] for p in predictions if p["number"] is not None]
    per_family_gt = {}
    per_family_matched = {}
    for gt_index, ann in enumerate(gt_boxes_info):
        family = ann["category_name"]
        per_family_gt[family] = per_family_gt.get(family, 0) + 1
        per_family_matched[family] = per_family_matched.get(family, 0) + (1 if gt_index in fam_matched_gt else 0)

    out_name = os.path.splitext(os.path.basename(image_path))[0] + "_number_eval.png"
    save_number_eval_debug(
        image_path,
        predictions,
        gt_boxes_info,
        loc_matched_pred,
        fam_matched_pred,
        fam_matched_gt,
        os.path.join(debug_dir, out_name),
    )

    localization_tp = len(loc_matched_pred)
    family_tp = len(fam_matched_pred)
    return {
        "gt_total": len(gt_boxes_info),
        "pred_total": len(predictions),
        "localization_tp": localization_tp,
        "family_tp": family_tp,
        "type_mismatch": localization_tp - family_tp,
        "fp": len(predictions) - family_tp,
        "fn": len(gt_boxes_info) - family_tp,
        "duplicate_numbers": len(numbers) - len(set(numbers)),
        "invalid_numbers": sum(1 for p in predictions if p["number"] is None or p["number"] < 0 or p["number"] > 15),
        "per_family_gt": per_family_gt,
        "per_family_matched": per_family_matched,
    }


def run_number_evaluation(args):
    """Run detailed localization and family evaluation from inside this file."""
    ensure_dir(args.debug_dir)
    coco_images, coco_annotations, _ = load_coco_annotations(args.coco_json)
    image_files = collect_images([args.images_dir])
    if args.limit is not None:
        image_files = image_files[: args.limit]

    total_gt = total_pred = total_loc_tp = total_family_tp = 0
    total_fp = total_fn = total_type_mismatch = 0
    total_duplicate_numbers = total_invalid_numbers = 0
    all_family_gt = {}
    all_family_matched = {}

    for image_path in image_files:
        gt_boxes_info = get_gt_boxes_for_image(os.path.basename(image_path), coco_images, coco_annotations)
        if not gt_boxes_info:
            continue
        stats = evaluate_number_image(image_path, gt_boxes_info, args.debug_dir, args.iou_threshold)
        total_gt += stats["gt_total"]
        total_pred += stats["pred_total"]
        total_loc_tp += stats["localization_tp"]
        total_family_tp += stats["family_tp"]
        total_fp += stats["fp"]
        total_fn += stats["fn"]
        total_type_mismatch += stats["type_mismatch"]
        total_duplicate_numbers += stats["duplicate_numbers"]
        total_invalid_numbers += stats["invalid_numbers"]
        for family, count in stats["per_family_gt"].items():
            all_family_gt[family] = all_family_gt.get(family, 0) + count
            all_family_matched[family] = all_family_matched.get(family, 0) + stats["per_family_matched"].get(family, 0)

    loc_precision = total_loc_tp / total_pred if total_pred else 0.0
    loc_recall = total_loc_tp / total_gt if total_gt else 0.0
    loc_f1 = 2.0 * loc_precision * loc_recall / (loc_precision + loc_recall) if (loc_precision + loc_recall) else 0.0
    fam_precision = total_family_tp / total_pred if total_pred else 0.0
    fam_recall = total_family_tp / total_gt if total_gt else 0.0
    fam_f1 = 2.0 * fam_precision * fam_recall / (fam_precision + fam_recall) if (fam_precision + fam_recall) else 0.0

    print("\n" + "-" * 86)
    print("Localization Only")
    print(f"  Precision          : {loc_precision:.3f}")
    print(f"  Recall             : {loc_recall:.3f}")
    print(f"  F1 Score           : {loc_f1:.3f}")
    print("\nNumber-Derived Family")
    print(f"  Total GT balls     : {total_gt}")
    print(f"  Total predicted    : {total_pred}")
    print(f"  Correct family TP  : {total_family_tp}")
    print(f"  Type mismatches    : {total_type_mismatch}")
    print(f"  Extra (FP)         : {total_fp}")
    print(f"  Missed (FN)        : {total_fn}")
    print(f"  Precision          : {fam_precision:.3f}")
    print(f"  Recall             : {fam_recall:.3f}")
    print(f"  F1 Score           : {fam_f1:.3f}")
    print("\nNumber Validity")
    print(f"  Invalid numbers    : {total_invalid_numbers}")
    print(f"  Duplicate numbers  : {total_duplicate_numbers}")
    print("\nPer Family")
    print("  Family         GT  Matched   Recall%   Missed")
    print("  " + "-" * 44)
    for family in sorted(all_family_gt):
        gt_count = all_family_gt[family]
        matched = all_family_matched.get(family, 0)
        missed = gt_count - matched
        recall_pct = 100.0 * matched / gt_count if gt_count else 0.0
        print(f"  {family:<12} {gt_count:>3} {matched:>8} {recall_pct:>8.1f}% {missed:>8}")
    print("-" * 86)


BASELINE_METRICS = {
    "ball_count_mae": 8.9400,
    "ball_count_accuracy": 0.1000,
    "bbox_detection_iou": 0.3566,
    "avg_undetected": 0.4761835742604974,
    "avg_correct": 0.0671,
    "avg_incorrect": 0.4567,
}


def predicted_label(prediction, class_mode):
    """Return a prediction label for professor-style scoring."""
    if class_mode == "number":
        return prediction.get("number")
    if class_mode == "family-from-number":
        return family_from_number(prediction.get("number"))
    return prediction.get("family")


def match_by_iou(predictions, gt_boxes_info, iou_threshold):
    """Match predictions to ground truth by descending IoU."""
    pairs = []
    for pred_index, pred in enumerate(predictions):
        pred_box = [pred["x"], pred["y"], pred["w"], pred["h"]]
        for gt_index, gt in enumerate(gt_boxes_info):
            iou = compute_iou(pred_box, gt["bbox"])
            if iou >= iou_threshold:
                pairs.append((iou, pred_index, gt_index))
    pairs.sort(reverse=True, key=lambda item: item[0])

    matched_predictions = set()
    matched_gt = set()
    matches = []
    for iou, pred_index, gt_index in pairs:
        if pred_index in matched_predictions or gt_index in matched_gt:
            continue
        matched_predictions.add(pred_index)
        matched_gt.add(gt_index)
        matches.append((pred_index, gt_index, iou))
    return matches


def evaluate_professor_image(image_path, gt_boxes_info, debug_dir, iou_threshold, class_mode, iou_average, verbose):
    """Evaluate one image with the professor-style metrics."""
    gt_boxes_info = [ann for ann in gt_boxes_info if ann["category_name"] in BALL_CATEGORIES]
    if verbose:
        result = detect_ball_numbers(image_path, debug_dir)
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            result = detect_ball_numbers(image_path, debug_dir)
    predictions = result["balls"]

    matches = match_by_iou(predictions, gt_boxes_info, iou_threshold)
    matched_gt = {gt_index for _, gt_index, _ in matches}
    correct = 0
    incorrect = 0
    matched_ious = []
    iou_by_gt = {gt_index: 0.0 for gt_index in range(len(gt_boxes_info))}
    for pred_index, gt_index, iou in matches:
        pred_label = predicted_label(predictions[pred_index], class_mode)
        gt_label = gt_boxes_info[gt_index]["category_name"]
        if pred_label == gt_label and pred_label is not None:
            correct += 1
        else:
            incorrect += 1
        matched_ious.append(iou)
        iou_by_gt[gt_index] = iou

    gt_count = len(gt_boxes_info)
    pred_count = len(predictions)
    bbox_iou = (
        sum(matched_ious) / len(matched_ious)
        if iou_average == "matched" and matched_ious
        else sum(iou_by_gt.values()) / gt_count if gt_count else 0.0
    )
    return {
        "gt_count": gt_count,
        "pred_count": pred_count,
        "count_abs_error": abs(pred_count - gt_count),
        "count_correct": int(pred_count == gt_count),
        "bbox_iou": bbox_iou,
        "undetected_pct": (gt_count - len(matched_gt)) / gt_count if gt_count else 0.0,
        "correct_pct": correct / gt_count if gt_count else 0.0,
        "incorrect_pct": incorrect / gt_count if gt_count else 0.0,
    }


def compute_professor_metrics(stats):
    """Aggregate per-image professor-style stats into summary metrics."""
    n_images = len(stats)
    return {
        "ball_count_mae": sum(item["count_abs_error"] for item in stats) / n_images,
        "ball_count_accuracy": sum(item["count_correct"] for item in stats) / n_images,
        "bbox_detection_iou": sum(item["bbox_iou"] for item in stats) / n_images,
        "avg_undetected": sum(item["undetected_pct"] for item in stats) / n_images,
        "avg_correct": sum(item["correct_pct"] for item in stats) / n_images,
        "avg_incorrect": sum(item["incorrect_pct"] for item in stats) / n_images,
    }


def run_professor_metrics(args):
    """Run professor-style metrics from inside this file."""
    ensure_dir(args.debug_dir)
    coco_images, coco_annotations, _ = load_coco_annotations(args.coco_json)
    image_paths = collect_images([args.images_dir])
    if args.limit is not None:
        image_paths = image_paths[: args.limit]

    stats = []
    for image_path in image_paths:
        gt_boxes_info = get_gt_boxes_for_image(os.path.basename(image_path), coco_images, coco_annotations)
        if not gt_boxes_info:
            continue
        item = evaluate_professor_image(
            image_path,
            gt_boxes_info,
            args.debug_dir,
            args.iou_threshold,
            args.class_mode,
            args.iou_average,
            args.verbose,
        )
        item["source"] = get_image_source(os.path.basename(image_path), coco_images)
        stats.append(item)

    if not stats:
        raise SystemExit("No images were evaluated.")

    metrics = compute_professor_metrics(stats)

    print(f"Ball Count MAE:  {metrics['ball_count_mae']:.4f}")
    print(f"Ball Count Accuracy:  {metrics['ball_count_accuracy']:.4f}")
    print(f"BBox Detection IOU:  {metrics['bbox_detection_iou']:.4f}")
    print(f"Average % of undetected balls: {metrics['avg_undetected']}")
    print(f"Average % of correctly classified balls:  {metrics['avg_correct']:.4f}")
    print(f"Average % of incorrectly classified balls:  {metrics['avg_incorrect']:.4f}")

    sources = sorted(set(item["source"] for item in stats))
    if len(sources) > 1:
        print("\nBreakdown by dataset source")
        print("-" * 90)
        header = f"{'Metric':<45}" + "".join(f"{source:>15}" for source in sources)
        print(header)
        print("-" * 90)
        per_source_metrics = {
            source: compute_professor_metrics([item for item in stats if item["source"] == source])
            for source in sources
        }
        labels = {
            "ball_count_mae": "Ball Count MAE",
            "ball_count_accuracy": "Ball Count Accuracy",
            "bbox_detection_iou": "BBox Detection IOU",
            "avg_undetected": "Average % of undetected balls",
            "avg_correct": "Average % of correctly classified balls",
            "avg_incorrect": "Average % of incorrectly classified balls",
        }
        for key, label in labels.items():
            row = f"{label:<45}"
            for source in sources:
                row += f"{per_source_metrics[source][key]:>15.4f}"
            print(row)
        counts_row = f"{'Image count':<45}"
        for source in sources:
            counts_row += f"{sum(1 for item in stats if item['source'] == source):>15d}"
        print(counts_row)

    if args.compare_baseline:
        labels = {
            "ball_count_mae": "Ball Count MAE",
            "ball_count_accuracy": "Ball Count Accuracy",
            "bbox_detection_iou": "BBox Detection IOU",
            "avg_undetected": "Average % of undetected balls",
            "avg_correct": "Average % of correctly classified balls",
            "avg_incorrect": "Average % of incorrectly classified balls",
        }
        lower_is_better = {"ball_count_mae", "avg_undetected", "avg_incorrect"}
        print("\nComparison with professor baseline")
        print("-" * 90)
        print(f"{'Metric':<45} {'Baseline':>12} {'Current':>12} {'Delta':>12} {'Status':>8}")
        print("-" * 90)
        for key, baseline in BASELINE_METRICS.items():
            current = metrics[key]
            delta = current - baseline
            improved = current < baseline if key in lower_is_better else current > baseline
            status = "better" if improved else "worse"
            print(f"{labels[key]:<45} {baseline:>12.4f} {current:>12.4f} {delta:>+12.4f} {status:>8}")


def run_submission(args):
    """Run the submission pipeline and write JSON in the example format."""
    global COLOR_PROTOTYPES
    COLOR_PROTOTYPES = load_color_prototypes(args.color_prototypes_json)

    ensure_dir(os.path.dirname(args.output_json) or ".")
    ensure_dir(args.debug_dir)
    ensure_dir(args.top_view_dir)

    if args.inputs:
        image_paths = collect_images(args.inputs)
    elif args.input_json:
        image_paths = load_input(args.input_json)
    else:
        image_paths = collect_images([])

    if not image_paths:
        raise SystemExit("No images found.")

    results = []
    for path in image_paths:
        
        print(f"Processing {path}")
        rich_result = detect_ball_numbers(path, args.debug_dir, args.top_view_dir)
        results.append(to_submission_result(rich_result, path))

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print(f"Saved predictions to {args.output_json}")


def build_parser():
    """Build the command-line parser with run/eval/metrics modes."""
    parser = argparse.ArgumentParser(description="8-ball pool detection project.")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    run_parser = subparsers.add_parser("run", help="Run detector and write submission JSON.")
    run_parser.add_argument("inputs", nargs="*", help="Image files or folders. If omitted, --input-json is used.")
    run_parser.add_argument("--input-json", default=DEFAULT_INPUT_JSON, help="Task input JSON with an image_path list.")
    run_parser.add_argument("--output-json", default=DEFAULT_OUTPUT_JSON, help="Where to save the submission JSON.")
    run_parser.add_argument("--debug-dir", default=DEFAULT_DEBUG_DIR, help="Where to save debug visualizations.")
    run_parser.add_argument("--top-view-dir", default=DEFAULT_TOP_VIEW_DIR, help="Where to save top-view images.")
    run_parser.add_argument("--color-prototypes-json", default=DEFAULT_COLOR_PROTOTYPES_JSON, help="Optional color prototypes JSON.")
    run_parser.set_defaults(func=run_submission)

    eval_parser = subparsers.add_parser("eval", help="Run detailed localization/family evaluation.")
    eval_parser.add_argument("--images-dir", default="development_set")
    eval_parser.add_argument("--coco-json", default="new/_annotations.coco.json")
    eval_parser.add_argument("--debug-dir", default="eval_output/ball_number_eval")
    eval_parser.add_argument("--iou-threshold", type=float, default=0.3)
    eval_parser.add_argument("--limit", type=int, default=None)
    eval_parser.set_defaults(func=run_number_evaluation)

    metrics_parser = subparsers.add_parser("professor-metrics", help="Run professor-style metrics.")
    metrics_parser.add_argument("--images-dir", default="development_set")
    metrics_parser.add_argument("--coco-json", default="new/_annotations.coco.json")
    metrics_parser.add_argument("--debug-dir", default="eval_output/professor_metrics")
    metrics_parser.add_argument("--iou-threshold", type=float, default=0.3)
    metrics_parser.add_argument("--class-mode", choices=("family", "family-from-number", "number"), default="family-from-number")
    metrics_parser.add_argument("--iou-average", choices=("all-gt", "matched"), default="all-gt")
    metrics_parser.add_argument("--limit", type=int, default=None)
    metrics_parser.add_argument("--verbose", action="store_true")
    metrics_parser.add_argument("--compare-baseline", action="store_true")
    metrics_parser.set_defaults(func=run_professor_metrics)

    return parser


def main(argv=None):
    """Dispatch the selected command-line mode."""
    if argv is None:
        argv = sys.argv[1:]
    modes = {"run", "eval", "professor-metrics"}
    if not argv or (argv[0] not in modes and argv[0] not in ("-h", "--help")):
        argv = ["run"] + argv

    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
