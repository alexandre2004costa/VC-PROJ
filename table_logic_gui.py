import glob
import os
import sys

import cv2
import numpy as np

from table_logic import (
    DEFAULTS,
    EDGE_NAMES,
    EDITABLE_RATIO_VIEWS,
    GAIN_PARAM_SUFFIXES,
    RATIO_TRACKBAR_MAX,
    detect_table,
    order_points,
    ratio_param_key,
    resolve_view,
)


WINDOW = "detect_table_tester"
CTRL_WINDOW = "controls"
WARP_WIDTH = 1000
WARP_HEIGHT = 500
TABLE_EVAL_COCO_PATH = "original/_annotations.coco.json"
VIEW_NAMES = ["RESULT", "MASK", "EDGES", "SCAN DEBUG", "WARP"]


def format_param_for_display(key, value):
    if key in ("min_scan_scale", "max_scan_scale"):
        return f"{float(value) / 100.0:.2f}"
    if key.startswith(("front_", "side_")):
        return f"{float(value) / 100.0:.2f}"
    if key == "inlier_thresh":
        return f"{float(value):.2f}"
    return str(value)


def rotate_warp_order(pts, quarter_turns):
    quarter_turns = quarter_turns % 4
    if quarter_turns == 0:
        return pts
    if quarter_turns == 1:
        return pts[[3, 0, 1, 2]]
    if quarter_turns == 2:
        return pts[[2, 3, 0, 1]]
    return pts[[1, 2, 3, 0]]


def quad_edge_lengths(pts):
    return (
        np.linalg.norm(pts[1] - pts[0]),
        np.linalg.norm(pts[2] - pts[1]),
        np.linalg.norm(pts[2] - pts[3]),
        np.linalg.norm(pts[3] - pts[0]),
    )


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


def warp_table_view_consistent(image, table_quad, view, width=WARP_WIDTH, height=WARP_HEIGHT):
    if table_quad is None or len(table_quad) != 4:
        return np.zeros((height, width, 3), dtype=np.uint8), None

    src = order_points_for_warp(table_quad, view)
    dst = warp_destination_for_view(view, width, height)
    transform = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(image, transform, (width, height))
    return warped, src


def put_text(img, text, pos, scale=0.52, color=(255, 255, 255), thickness=1):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def print_table_eval_score(image_path, score_info):
    basename = os.path.basename(image_path)
    if score_info is None:
        print(f"[table-eval] {basename}: unavailable")
        return
    if "error" in score_info:
        print(f"[table-eval] {basename}: {score_info['error']}")
        return

    print(
        f"[table-eval] {basename}  "
        f"dots={score_info['dot_count']}  "
        f"carpet={score_info['carpet_score']:.3f} "
        f"(ang {score_info['carpet_mean_angle_deg']:.2f} deg  "
        f"viol {score_info['carpet_mean_violation_px']:.1f}px)  "
        f"table={score_info['table_score']:.3f} "
        f"(ang {score_info['table_mean_angle_deg']:.2f} deg  "
        f"abs {score_info['table_mean_distance_px']:.1f}px  "
        f"asym {score_info['table_mean_weighted_distance_px']:.1f}px  "
        f"outside {score_info['table_mean_outside_error_px']:.1f}px  "
        f"inside {score_info['table_mean_inside_error_px']:.1f}px  "
        f"ref {score_info['table_reference_source']})  "
        f"overall={score_info['overall_score']:.3f}"
    )


def build_views(image, params, image_path=None, eval_context=None):
    from table_eval_core import score_detected_quads

    final_quad, carpet_quad, mask, debug_data = detect_table(image, params)
    view = resolve_view(image, params)
    warped_table, warp_src = warp_table_view_consistent(image, final_quad, view)
    score_info = None

    if eval_context is not None and image_path is not None:
        try:
            score_info = score_detected_quads(
                image_path=image_path,
                pred_carpet=carpet_quad,
                pred_table=final_quad,
                images_by_key=eval_context["images_by_key"],
                annotations_by_image=eval_context["annotations_by_image"],
            )
        except Exception as exc:
            score_info = {"error": str(exc)}

    dot_quad = None
    dot_centers = None
    truth_table_quad = None
    if score_info is not None and "error" not in score_info:
        dot_quad = score_info.get("dot_quad")
        dot_centers = score_info.get("dot_centers")
        truth_table_quad = score_info.get("ref_table_quad")

    def draw_quads(img, include_dot_quad=False):
        if include_dot_quad and dot_quad is not None:
            cv2.polylines(img, [dot_quad], True, (255, 255, 255), 2)
        if truth_table_quad is not None:
            cv2.polylines(img, [truth_table_quad], True, (0, 255, 0), 2)
        if final_quad is not None:
            cv2.polylines(img, [final_quad], True, (255, 0, 0), 2)
        if carpet_quad is not None:
            cv2.polylines(img, [carpet_quad], True, (0, 255, 255), 2)

    def draw_offset_line(img, edge_info, key, color, thickness):
        start, end = edge_info[key]
        p1 = edge_info["p1"] + edge_info["normal"] * start
        p2 = edge_info["p2"] + edge_info["normal"] * end
        cv2.line(img, tuple(np.int32(np.round(p1))), tuple(np.int32(np.round(p2))), color, thickness)

    status = (
        f"border={params['border_expand']}  "
        f"min_scan_scale={params['min_scan_scale']/100:.2f}  "
        f"max_scan_scale={params['max_scan_scale']/100:.2f}  "
        f"samples={params['n_samples']}  "
        f"inlier={params['inlier_thresh']}"
    )

    result = image.copy()
    draw_quads(result, include_dot_quad=True)
    if dot_centers is not None:
        for point in dot_centers:
            px, py = int(round(point[0])), int(round(point[1]))
            cv2.circle(result, (px, py), 7, (255, 0, 255), 2)
            cv2.circle(result, (px, py), 2, (255, 255, 255), -1)
    put_text(result, "VIEW: RESULT  |  dots=magenta  truth=green  final=blue  carpet=yellow", (10, 22))
    put_text(result, status, (10, 44), scale=0.42, color=(200, 200, 200))

    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    draw_quads(mask_bgr)
    put_text(mask_bgr, "VIEW: MASK", (10, 22))
    put_text(mask_bgr, status, (10, 44), scale=0.42, color=(200, 200, 200))

    edges = image.copy()
    if carpet_quad is not None:
        ov = edges.copy()
        cv2.fillPoly(ov, [carpet_quad], (180, 120, 40))
        cv2.addWeighted(ov, 0.25, edges, 0.75, 0, edges)
    if final_quad is not None:
        ov2 = edges.copy()
        cv2.fillPoly(ov2, [final_quad], (40, 40, 200))
        cv2.addWeighted(ov2, 0.15, edges, 0.85, 0, edges)
    draw_quads(edges)
    put_text(edges, "VIEW: EDGES", (10, 22))
    put_text(edges, status, (10, 44), scale=0.42, color=(200, 200, 200))

    scan_dbg = image.copy()
    edge_colors = [(0, 200, 255), (255, 100, 0), (0, 255, 100), (200, 0, 255)]
    for edge_idx, edge_info in enumerate(debug_data):
        col = edge_colors[edge_idx % len(edge_colors)]
        draw_offset_line(scan_dbg, edge_info, "scan_range", (0, 255, 0), 2)
        draw_offset_line(scan_dbg, edge_info, "scan_limit", (0, 0, 255), 2)
        for sample, hit in edge_info["rays"]:
            sx, sy = int(round(sample[0])), int(round(sample[1]))
            cv2.circle(scan_dbg, (sx, sy), 2, col, -1)
            if hit is not None:
                hx, hy = int(round(hit[0])), int(round(hit[1]))
                cv2.line(scan_dbg, (sx, sy), (hx, hy), col, 1)
                cv2.circle(scan_dbg, (hx, hy), 3, (0, 255, 0), -1)
    draw_quads(scan_dbg)
    put_text(scan_dbg, "VIEW: SCAN DEBUG", (10, 22))
    put_text(scan_dbg, "scan min=green  scan max=red", (10, 44), scale=0.42, color=(220, 220, 220))
    put_text(scan_dbg, status, (10, 66), scale=0.42, color=(200, 200, 200))

    warp_view = warped_table.copy()
    put_text(warp_view, f"VIEW: WARP  |  classified={view}", (10, 22))
    if warp_src is None:
        put_text(warp_view, "No table quad available for warping", (10, 44), scale=0.48, color=(210, 210, 210))

    return (result, mask_bgr, edges, scan_dbg, warp_view), score_info


def print_active_params(params):
    print("Active params:")
    for key in sorted(params):
        print(f"  {key}: {format_param_for_display(key, params[key])}")


CONTROL_SPECS = [
    {"param": "border_expand", "label": "border", "default": int(round(DEFAULTS["border_expand"])), "max": 200, "offset": 0},
    {"param": "min_scan_scale", "label": "minScan", "default": int(round(DEFAULTS["min_scan_scale"])), "max": 300, "offset": 0},
    {"param": "max_scan_scale", "label": "maxScan", "default": int(round(DEFAULTS["max_scan_scale"])), "max": 300, "offset": 0},
    {"param": "inlier_thresh", "label": "inlier", "default": int(round(float(DEFAULTS["inlier_thresh"]) * 100.0)), "max": 2000, "offset": 0},
]

edge_label_prefix = {"top": "Top", "right": "Rgt", "bottom": "Bot", "left": "Lft"}
gain_label_prefix = {
    "depth_gain": "DepG",
    "lateral_gain": "LatG",
    "vertical_gain": "VerG",
    "skew_gain": "SkwG",
}

for view in EDITABLE_RATIO_VIEWS:
    view_prefix = "f" if view == "front" else "s"
    for edge_name in EDGE_NAMES:
        CONTROL_SPECS.append({
            "param": ratio_param_key(view, edge_name, "start"),
            "label": f"{view_prefix}{edge_label_prefix[edge_name]}S",
            "default": int(round(DEFAULTS[ratio_param_key(view, edge_name, "start")])),
            "max": RATIO_TRACKBAR_MAX,
            "offset": 0,
        })
        CONTROL_SPECS.append({
            "param": ratio_param_key(view, edge_name, "end"),
            "label": f"{view_prefix}{edge_label_prefix[edge_name]}E",
            "default": int(round(DEFAULTS[ratio_param_key(view, edge_name, "end")])),
            "max": RATIO_TRACKBAR_MAX,
            "offset": 0,
        })
    for suffix in GAIN_PARAM_SUFFIXES:
        gain_name = f"{view}_{suffix}"
        CONTROL_SPECS.append({
            "param": gain_name,
            "label": f"{view_prefix}{gain_label_prefix[suffix]}",
            "default": int(round(DEFAULTS[gain_name] + 200)),
            "max": 400,
            "offset": 200,
        })


def print_control_legend():
    print("Controls legend:")
    for spec in CONTROL_SPECS:
        print(f"  {spec['label']:<8} -> {spec['param']}")


def create_controls():
    cv2.namedWindow(CTRL_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CTRL_WINDOW, 760, 900)
    for spec in CONTROL_SPECS:
        cv2.createTrackbar(spec["label"], CTRL_WINDOW, spec["default"], spec["max"], lambda x: None)


def read_params():
    params = DEFAULTS.copy()
    for spec in CONTROL_SPECS:
        raw_value = cv2.getTrackbarPos(spec["label"], CTRL_WINDOW)
        if spec["param"] == "inlier_thresh":
            params[spec["param"]] = raw_value / 100.0
        else:
            params[spec["param"]] = raw_value - spec["offset"]
    params["n_samples"] = DEFAULTS["n_samples"]
    return params


def collect_images(args):
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
    if not args:
        paths = []
        for ext in exts:
            paths += glob.glob(ext)
        return sorted(paths)
    if len(args) == 1 and os.path.isdir(args[0]):
        paths = []
        for ext in exts:
            paths += glob.glob(os.path.join(args[0], ext))
        return sorted(paths)
    return [arg for arg in args if os.path.isfile(arg)]


def main():
    from table_eval_core import load_coco_annotations

    image_paths = collect_images(sys.argv[1:])
    if not image_paths:
        print("No images found. Pass a folder or filenames as arguments.")
        sys.exit(1)

    params = DEFAULTS.copy()
    print(f"Found {len(image_paths)} image(s).")
    print("Using the main viewer window plus a controls window for table params.")
    print("Keys: V=cycle view  N/P=next/prev  S=save  Q=quit")
    print_active_params(params)
    print_control_legend()

    eval_context = None
    if os.path.isfile(TABLE_EVAL_COCO_PATH):
        try:
            images_by_key, annotations_by_image, _ = load_coco_annotations(TABLE_EVAL_COCO_PATH)
            eval_context = {
                "images_by_key": images_by_key,
                "annotations_by_image": annotations_by_image,
            }
            print(f"Loaded table-eval dots from {TABLE_EVAL_COCO_PATH}")
        except Exception as exc:
            print(f"[table-eval] Failed to load {TABLE_EVAL_COCO_PATH}: {exc}")
    else:
        print(f"[table-eval] COCO file not found: {TABLE_EVAL_COCO_PATH}")

    create_controls()
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 720)

    img_idx = 0
    view_idx = 0
    image = cv2.imread(image_paths[0])
    views = None
    pending_score_print = True

    while True:
        current_params = read_params()
        if current_params != params:
            params = current_params
            views = None
            pending_score_print = True

        if views is None:
            views, score_info = build_views(
                image,
                params,
                image_path=image_paths[img_idx],
                eval_context=eval_context,
            )
            if pending_score_print:
                print_table_eval_score(image_paths[img_idx], score_info)
                pending_score_print = False

        display = views[view_idx]
        title = f"[{img_idx+1}/{len(image_paths)}] {os.path.basename(image_paths[img_idx])} - {VIEW_NAMES[view_idx]}"
        cv2.setWindowTitle(WINDOW, title)
        cv2.imshow(WINDOW, display)

        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("v"):
            view_idx = (view_idx + 1) % len(VIEW_NAMES)
        elif key in (ord("n"), 83):
            img_idx = (img_idx + 1) % len(image_paths)
            image = cv2.imread(image_paths[img_idx])
            views = None
            pending_score_print = True
        elif key in (ord("p"), 81):
            img_idx = (img_idx - 1) % len(image_paths)
            image = cv2.imread(image_paths[img_idx])
            views = None
            pending_score_print = True
        elif key == ord("s"):
            fname = f"save_{os.path.splitext(os.path.basename(image_paths[img_idx]))[0]}_{VIEW_NAMES[view_idx].replace(' ', '_')}.png"
            cv2.imwrite(fname, views[view_idx])
            print(f"Saved: {fname}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
