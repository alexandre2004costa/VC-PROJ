"""
test_detect_table.py
────────────────────
Standalone tester for the detect_table + detect_table_edges pipeline.
Shows the image GUI and uses the current DEFAULTS values directly, without
opening the old parameter trackbar window.

Controls:
  V        — cycle view  (RESULT → MASK → EDGES → SCAN DEBUG → WARP)
  N / →    — next image
  P / ←    — previous image
  S        — save current view as PNG
  Q / Esc  — quit

Usage:
  python test_detect_table.py                     # uses current directory
  python test_detect_table.py path/to/images      # uses given folder
  python test_detect_table.py img1.jpg img2.jpg   # explicit files
"""

import cv2
import numpy as np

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


def build_felt_mask(image):
    # A mesa do dataset tem felt azul. Isolamos primeiro esses tons para
    # tornar a geometria da mesa mais estável.
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([80, 35, 45]), np.array([112, 255, 255]))

    kernel = np.ones((9, 9), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return mask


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
    return classify_view(extract_view_features_from_image(image))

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
    "border_expand": 30,
    "min_scan_scale": 15,   # x 0.01 -> 0.15
    "max_scan_scale": 150,  # x 0.01 -> 1.50
    "n_samples": 200,
    "inlier_thresh": 2,

    # Table quad border-ratio parameters.
    **ratio_defaults_from_presets(),
    "front_depth_gain": 0,
    "front_lateral_gain": 0,
    "front_vertical_gain": 0,
    "front_skew_gain": 0,
    "side_depth_gain": 0,
    "side_lateral_gain": 0,
    "side_vertical_gain": 0,
    "side_skew_gain": 0,
}

DEFAULTS.update({
    "border_expand": 122,
    "max_scan_scale": 84,
    "min_scan_scale": 20,
    "inlier_thresh": 10.37,

    "front_bottom_end": 121,#109
    "front_bottom_start": 100,#106
    "front_depth_gain": 53,
    "front_lateral_gain": 59,
    "front_left_end": 121,#156
    "front_left_start": 157,
    "front_right_end": 148,#99
    "front_right_start": 123,#99
    "front_skew_gain": 3,
    "front_top_end": 19,#15
    "front_top_start": 20,#12
    "front_vertical_gain": -15,

    "side_bottom_end": 261,
    "side_bottom_start": 179,
    "side_depth_gain": -112,
    "side_lateral_gain": -73,
    "side_left_end": 18,
    "side_left_start": 182,
    "side_right_end": 175,
    "side_right_start": 92,
    "side_skew_gain": -2,
    "side_top_end": 52,
    "side_top_start": 43,
    "side_vertical_gain": 107,
})

DEFAULTS.update({
    "front_bottom_end": 201,
    "front_bottom_start": 91,
    "front_depth_gain": -110.99999999999999,
    "front_lateral_gain": 40.000000000000013,
    "front_left_end": 162,
    "front_left_start": 204,
    "front_right_end": 149,
    "front_right_start": 101,
    "front_skew_gain": -14.99999999999999,
    "front_top_end": 50,
    "front_top_start": 35,
    "front_vertical_gain": -71
})

BASE_TABLE_PARAMS = {
    "border_expand": 30,
    "min_scan_scale": 15,
    "max_scan_scale": 150,
    "n_samples": 40,
    "inlier_thresh": 2,
}

TABLE_PARAMS_BY_VIEW = {
    "front": {},
    "side": {
        "border_expand": 42,
        "min_scan_scale": 8,
        "max_scan_scale": 220,
        "n_samples": 80,
        "inlier_thresh": 4,
    },
    "top_down": {
        "border_expand": 24,
        "min_scan_scale": 5,
        "max_scan_scale": 120,
        "n_samples": 70,
        "inlier_thresh": 2,
    },
}


def normalize_detect_table_params(params=None):
    normalized = DEFAULTS.copy()
    normalized.update(BASE_TABLE_PARAMS)
    if params:
        normalized.update(params)
    return normalized


def table_params_for_view(view, overrides=None):
    params = normalize_detect_table_params()
    params.update(TABLE_PARAMS_BY_VIEW.get(view, {}))
    if view is not None:
        params["view"] = view
    if overrides:
        params.update(overrides)
    return params


def table_params_for_image(image, overrides=None):
    view = overrides.get("view") if overrides is not None else None
    if view in (None, "unknown", "custom"):
        view = classify_image_view(image)
    return table_params_for_view(view, overrides=overrides)

#  0.83783 Params = [border_expand: 105, max_scan_scale: 1.06, min_scan_scale: 0.13, inlier_thresh: 3.86, front_bottom_end: 0.51, front_bottom_start: 0.35, front_depth_gain: -0.3799999999999999, front_lateral_gain: -0.42999999999999994, front_left_end: 0.66, front_left_start: 1.82, front_right_end: 1.85, front_right_start: 1.83, front_skew_gain: 1.0000000000000002, front_top_end: 0.32, front_top_start: 0.05, front_vertical_gain: 0.28, side_bottom_end: 1.49, side_bottom_start: 1.5, side_depth_gain: -0.18999999999999995, side_lateral_gain: 0.15000000000000013, side_left_end: 0.9900000000000001, side_left_start: 0.78, side_right_end: 1.34, side_right_start: 1.1500000000000001, side_skew_gain: 0.020000000000000018, side_top_end: 0.24, side_top_start: 0.14, side_vertical_gain: -0.8499999999999999]
# 873 Params = [border_expand: 69, max_scan_scale: 1.17, min_scan_scale: 0.16, inlier_thresh: 8.86, front_bottom_end: 0.6000000000000001, front_bottom_start: 0.49, front_depth_gain: 0.24, front_lateral_gain: 0.33000000000000007, front_left_end: 0.52, front_left_start: 1.2400000000000002, front_right_end: 2.9699999999999998, front_right_start: 2.18, front_skew_gain: 0.13000000000000012, front_top_end: 0.11, front_top_start: 0.13, front_vertical_gain: 0.30000000000000004, side_bottom_end: 0.9199999999999999, side_bottom_start: 3.7300000000000004, side_depth_gain: -0.3999999999999999, side_lateral_gain: -0.3699999999999999, side_left_end: 0.5, side_left_start: 1.7000000000000002, side_right_end: 1.98, side_right_start: 0.47, side_skew_gain: 0.020000000000000018, side_top_end: 0.43, side_top_start: 0.21000000000000002, side_vertical_gain: 0.52]
# 882 Params = [border_expand: 122, max_scan_scale: 0.8400000000000001, min_scan_scale: 0.2, inlier_thresh: 10.370000000000001, front_bottom_end: 1.09, front_bottom_start: 1.06, front_depth_gain: 0.53, front_lateral_gain: 0.5900000000000001, front_left_end: 1.56, front_left_start: 1.57, front_right_end: 0.99, front_right_start: 0.99, front_skew_gain: 0.030000000000000027, front_top_end: 0.15000000000000002, front_top_start: 0.12000000000000001, front_vertical_gain: -0.1499999999999999, side_bottom_end: 2.6100000000000003, side_bottom_start: 1.79, side_depth_gain: -1.1199999999999999, side_lateral_gain: -0.73, side_left_end: 0.18, side_left_start: 1.82, side_right_end: 1.75, side_right_start: 0.92, side_skew_gain: -0.020000000000000018, side_top_end: 0.52, side_top_start: 0.43, side_vertical_gain: 1.07]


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


def warp_table(image, table_quad):
    pts = table_quad.reshape(4, 2)
    rect = order_points(pts)

    max_width = 1000
    max_height = 500

    dst = np.array([
        [0, max_height - 1],
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
    ], dtype="float32")

    transform = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, transform, (max_width, max_height))

    return warped
