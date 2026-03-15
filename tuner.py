"""
Ball Detection Parameter Tuner
================================
Interactively adjust detection parameters using OpenCV trackbars.
Press:
  Q      - quit
  S      - save current parameters to params.txt
  N      - next image
  P      - previous image
  M      - toggle between showing MASK and RESULT overlay
"""

import cv2
import numpy as np
import os
import sys
import json
from table import detect_table
from ball import get_expected_ball_area

# ── Parameters with defaults ──────────────────────────────────────────────────
PARAMS = {
    # Felt HSV range (adaptive offset from sampled felt color)
    "felt_h_margin":  8,     # ± hue margin around felt color
    "felt_s_margin":  40,    # saturation margin below felt
    "felt_v_margin":  50,    # value margin below felt

    # Dark mask (removes rails/shadows)
    "dark_s_max":     60,    # max saturation for "dark"
    "dark_v_max":     25,    # max value for "dark" (raise to include black ball region)

    # Morphology
    "erode_table":    15,    # kernel size to erode table mask (removes rail border)
    "morph_kernel":   5,     # open/close kernel size

    # Contour filters
    "area_min_pct":   40,    # % of expected area (minimum)
    "area_max_pct":   250,   # % of expected area (maximum)
    "circularity_min":35,    # minimum circularity * 100 (0.35 → 35)
    "aspect_min":     25,    # minimum aspect ratio * 100 (0.25 → 25)
    "aspect_max":     400,   # maximum aspect ratio * 100 (4.0 → 400)
}

# ── State ─────────────────────────────────────────────────────────────────────
state = {
    "show_mask":    False,
    "image_idx":    0,
    "image":        None,
    "table_quad":   None,
    "images":       [],
    "window":       "Ball Detection Tuner",
    "ctrl_window":  "Parameters",
}


def get_params_from_trackbars():
    w = state["ctrl_window"]
    return {
        "felt_h_margin":   cv2.getTrackbarPos("felt_h_margin",  w),
        "felt_s_margin":   cv2.getTrackbarPos("felt_s_margin",  w),
        "felt_v_margin":   cv2.getTrackbarPos("felt_v_margin",  w),
        "dark_s_max":      cv2.getTrackbarPos("dark_s_max",     w),
        "dark_v_max":      cv2.getTrackbarPos("dark_v_max",     w),
        "erode_table":     cv2.getTrackbarPos("erode_table",    w),
        "morph_kernel":    cv2.getTrackbarPos("morph_kernel",   w),
        "area_min_pct":    cv2.getTrackbarPos("area_min_pct",   w),
        "area_max_pct":    cv2.getTrackbarPos("area_max_pct",   w),
        "circularity_min": cv2.getTrackbarPos("circ_min",       w),
        "aspect_min":      cv2.getTrackbarPos("aspect_min",     w),
        "aspect_max":      cv2.getTrackbarPos("aspect_max",     w),
    }


def run_detection(image, table_quad, p):
    """Run detection with given parameters, return (mask, result_image, ball_count)."""
    debug_image = image.copy()
    h, w = image.shape[:2]

    # Table mask
    table_mask = np.zeros((h, w), dtype=np.uint8)
    pts = table_quad.reshape(-1, 2).astype(np.int32)
    cv2.fillPoly(table_mask, [pts], 255)

    k_size = max(3, p["erode_table"] | 1)  # must be odd and >= 3
    erode_kernel     = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    table_mask_inner = cv2.erode(table_mask, erode_kernel)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Sample felt color from table center
    M = cv2.moments(pts.reshape(-1, 1, 2))
    if M["m00"] == 0:
        return np.zeros((h, w), dtype=np.uint8), debug_image, 0
    cx_table = int(M["m10"] / M["m00"])
    cy_table = int(M["m01"] / M["m00"])
    patch  = hsv[max(0,cy_table-15):cy_table+15, max(0,cx_table-15):cx_table+15]
    felt_h = float(np.median(patch[:,:,0]))
    felt_s = float(np.median(patch[:,:,1]))
    felt_v = float(np.median(patch[:,:,2]))

    lower_felt = np.array([max(0,   felt_h - p["felt_h_margin"]),
                           max(0,   felt_s - p["felt_s_margin"]),
                           max(0,   felt_v - p["felt_v_margin"])])
    upper_felt = np.array([min(180, felt_h + p["felt_h_margin"]), 255, 255])

    blue_mask = cv2.inRange(hsv, lower_felt, upper_felt)
    non_blue  = cv2.bitwise_not(blue_mask)
    ball_mask = cv2.bitwise_and(non_blue, non_blue, mask=table_mask_inner)

    lower_dark = np.array([0, 0, 0])
    upper_dark = np.array([180, p["dark_s_max"], p["dark_v_max"]])
    dark_mask  = cv2.inRange(hsv, lower_dark, upper_dark)
    ball_mask  = cv2.bitwise_and(ball_mask, cv2.bitwise_not(dark_mask))

    mk = max(3, p["morph_kernel"] | 1)
    kernel    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))
    ball_mask = cv2.morphologyEx(ball_mask, cv2.MORPH_OPEN,  kernel)
    ball_mask = cv2.morphologyEx(ball_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(ball_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    circ_threshold = p["circularity_min"] / 100.0
    aspect_min     = p["aspect_min"]      / 100.0
    aspect_max     = p["aspect_max"]      / 100.0

    balls = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 30:
            continue
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue
        circularity = (4 * np.pi * area) / (perimeter ** 2)
        if circularity < circ_threshold:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        ar = bw / bh if bh > 0 else 0
        if ar < aspect_min or ar > aspect_max:
            continue

        bcx, bcy = x + bw // 2, y + bh // 2
        expected_area, expected_diam = get_expected_ball_area(bcx, bcy, table_quad)
        area_min = expected_area * (p["area_min_pct"] / 100.0)
        area_max = expected_area * (p["area_max_pct"] / 100.0)

        if not (area_min <= area <= area_max):
            continue

        balls.append((x, y, bw, bh, bcx, bcy, expected_diam))

    for (x, y, bw, bh, bcx, bcy, expected_diam) in balls:
        cv2.rectangle(debug_image, (x, y), (x+bw, y+bh), (0, 255, 0), 2)
        cv2.circle(debug_image, (bcx, bcy), int(expected_diam / 2), (255, 255, 0), 1)

    # Draw table boundary
    cv2.polylines(debug_image, [pts], True, (255, 0, 0), 2)

    # Stats overlay
    lines = [
        f"Balls detected: {len(balls)}",
        f"Felt HSV: H={felt_h:.0f} S={felt_s:.0f} V={felt_v:.0f}",
        f"Felt range: [{lower_felt[0]:.0f},{lower_felt[1]:.0f},{lower_felt[2]:.0f}]"
        f" -> [{upper_felt[0]:.0f},{upper_felt[1]:.0f},{upper_felt[2]:.0f}]",
        f"[M] {'MASK' if state['show_mask'] else 'RESULT'} | [N/P] next/prev | [S] save | [Q] quit",
    ]
    for i, line in enumerate(lines):
        cv2.putText(debug_image, line, (10, 25 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        cv2.putText(debug_image, line, (10, 25 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 1)

    return ball_mask, debug_image, len(balls)


def on_trackbar_change(_):
    """Called whenever any trackbar moves — rerun detection and refresh display."""
    if state["image"] is None or state["table_quad"] is None:
        return

    p = get_params_from_trackbars()
    mask, result, count = run_detection(state["image"], state["table_quad"], p)

    # Resize for display (keep aspect ratio, max 1280 wide)
    display = mask if state["show_mask"] else result
    dh, dw  = display.shape[:2]
    max_w   = 1280
    if dw > max_w:
        scale   = max_w / dw
        display = cv2.resize(display, (max_w, int(dh * scale)))

    if state["show_mask"]:
        display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)

    cv2.imshow(state["window"], display)


def load_image(path):
    image = cv2.imread(path)
    if image is None:
        print(f"[WARN] Could not load: {path}")
        return
    state["image"] = image
    table_quad, _ = detect_table(image)
    if table_quad is None:
        print(f"[WARN] Table not detected in: {path}")
    state["table_quad"] = table_quad
    print(f"Loaded: {os.path.basename(path)}  "
          f"{'Table found ✅' if table_quad is not None else 'Table NOT found ❌'}")
    # Update window title
    cv2.setWindowTitle(state["window"],
                       f"Ball Detection Tuner — {os.path.basename(path)}")
    on_trackbar_change(0)


def save_params(p):
    out = {k: v for k, v in p.items()}
    # Convert trackbar integers back to real values
    out["circularity_min"] = p["circularity_min"] / 100.0
    out["aspect_min"]      = p["aspect_min"]      / 100.0
    out["aspect_max"]      = p["aspect_max"]      / 100.0
    out["area_min_pct"]    = p["area_min_pct"]    / 100.0
    out["area_max_pct"]    = p["area_max_pct"]    / 100.0
    with open("tuned_params.json", "w") as f:
        json.dump(out, f, indent=2)
    print("✅ Parameters saved to tuned_params.json")
    print(json.dumps(out, indent=2))


def main():
    # ── Collect images ─────────────────────────────────────────────────────────
    if len(sys.argv) > 1:
        path = sys.argv[1]
        if os.path.isdir(path):
            exts = (".jpg", ".jpeg", ".png")
            state["images"] = sorted([
                os.path.join(path, f) for f in os.listdir(path)
                if f.lower().endswith(exts)
            ])
        else:
            state["images"] = [path]
    else:
        # Default: look for development_set folder
        folder = "development_set"
        if os.path.isdir(folder):
            exts = (".jpg", ".jpeg", ".png")
            state["images"] = sorted([
                os.path.join(folder, f) for f in os.listdir(folder)
                if f.lower().endswith(exts)
            ])
        else:
            print("Usage: python tuner.py <image_or_folder>")
            print("       or place images in 'development_set/' folder")
            sys.exit(1)

    if not state["images"]:
        print("No images found!")
        sys.exit(1)

    print(f"Loaded {len(state['images'])} images")

    # ── Create windows ─────────────────────────────────────────────────────────
    cv2.namedWindow(state["window"],    cv2.WINDOW_NORMAL)
    cv2.namedWindow(state["ctrl_window"], cv2.WINDOW_NORMAL)
    cv2.resizeWindow(state["ctrl_window"], 500, 620)

    w = state["ctrl_window"]

    # ── Create trackbars ───────────────────────────────────────────────────────
    # (name, window, default, max, callback)
    trackbars = [
        # Felt masking
        ("felt_h_margin",  w, PARAMS["felt_h_margin"],  30,  on_trackbar_change),
        ("felt_s_margin",  w, PARAMS["felt_s_margin"],  100, on_trackbar_change),
        ("felt_v_margin",  w, PARAMS["felt_v_margin"],  100, on_trackbar_change),
        # Dark removal
        ("dark_s_max",     w, PARAMS["dark_s_max"],     255, on_trackbar_change),
        ("dark_v_max",     w, PARAMS["dark_v_max"],     100, on_trackbar_change),
        # Morphology
        ("erode_table",    w, PARAMS["erode_table"],    40,  on_trackbar_change),
        ("morph_kernel",   w, PARAMS["morph_kernel"],   20,  on_trackbar_change),
        # Size filter (as % of expected area)
        ("area_min_pct",   w, PARAMS["area_min_pct"],   100, on_trackbar_change),
        ("area_max_pct",   w, PARAMS["area_max_pct"],   500, on_trackbar_change),
        # Shape filters (x100 to avoid floats)
        ("circ_min",       w, PARAMS["circularity_min"],100, on_trackbar_change),
        ("aspect_min",     w, PARAMS["aspect_min"],     100, on_trackbar_change),
        ("aspect_max",     w, PARAMS["aspect_max"],     800, on_trackbar_change),
    ]

    for name, win, default, maxval, cb in trackbars:
        cv2.createTrackbar(name, win, default, maxval, cb)

    # ── Load first image ───────────────────────────────────────────────────────
    load_image(state["images"][state["image_idx"]])

    # ── Main loop ──────────────────────────────────────────────────────────────
    print("\nControls:")
    print("  Q     — quit")
    print("  S     — save current params to tuned_params.json")
    print("  M     — toggle mask / result view")
    print("  N     — next image")
    print("  P     — previous image")

    while True:
        key = cv2.waitKey(50) & 0xFF

        if key == ord('q') or key == 27:
            break

        elif key == ord('s'):
            save_params(get_params_from_trackbars())

        elif key == ord('m'):
            state["show_mask"] = not state["show_mask"]
            on_trackbar_change(0)

        elif key == ord('n'):
            state["image_idx"] = (state["image_idx"] + 1) % len(state["images"])
            load_image(state["images"][state["image_idx"]])

        elif key == ord('p'):
            state["image_idx"] = (state["image_idx"] - 1) % len(state["images"])
            load_image(state["images"][state["image_idx"]])

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()