"""
Ball Detection Parameter Tuner
================================
Three windows:
  1. Result viewer  — shows mask / result / contours view
  2. Mask params    — controls felt masking and morphology
  3. Contour params — controls contour filtering (circularity, area, aspect ratio)

Press:
  Q      - quit
  S      - save all parameters to tuned_params.json
  N      - next image
  P      - previous image
  V      - cycle view: RESULT → MASK → CONTOURS (all blobs before filtering)
"""

import cv2
import numpy as np
import os
import sys
import json
from table import detect_table as detect_table_org
from table_detect import detect_table

from ball import build_mask, filter_contours

# ── View modes ────────────────────────────────────────────────────────────────
VIEW_RESULT   = 0   # final detections on original image
VIEW_MASK     = 1   # binary ball mask after felt/dark removal
VIEW_CONTOURS = 2   # all contours before filtering, color coded by rejection reason
VIEW_LABELS   = ["RESULT", "MASK", "CONTOURS (pre-filter)"]


def resize_for_display(img, max_w=1280):
    h, w = img.shape[:2]
    if w > max_w:
        scale = max_w / w
        img   = cv2.resize(img, (max_w, int(h * scale)))
    return img


def put_text(img, text, pos, scale=0.55, thickness=1):
    """White text with black outline for readability on any background."""
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (255,255,255), thickness+1)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0),       thickness)


# ── Default parameter values ──────────────────────────────────────────────────
MASK_DEFAULTS = {
    "felt_h_margin": 8,
    "felt_s_margin": 40,
    "felt_v_margin": 50,
    "dark_s_max":    60,
    "dark_v_max":    25,
    "erode_table":   15,
    "morph_kernel":  5,
}

CONTOUR_DEFAULTS = {
    "min_abs_area":    150,
    "area_max":        6000,
    "circularity_min": 40,   # 0.40
    "aspect_min":      25,   # 0.25
    "aspect_max":      400,  # 4.00
}

# ── Global state ──────────────────────────────────────────────────────────────
state = {
    "view":        VIEW_RESULT,
    "image_idx":   0,
    "image":       None,
    "table_quad":  None,
    "images":      [],
    # window names
    "win_view":    "[ Viewer ]  V=cycle view  N/P=image  S=save  Q=quit",
    "win_mask":    "Mask Parameters",
    "win_contour": "Contour Filter Parameters",
}


# ── Read all trackbar values ──────────────────────────────────────────────────
def get_mask_params():
    w = state["win_mask"]
    return {
        "felt_h_margin": cv2.getTrackbarPos("felt_h_margin", w),
        "felt_s_margin": cv2.getTrackbarPos("felt_s_margin", w),
        "felt_v_margin": cv2.getTrackbarPos("felt_v_margin", w),
        "dark_s_max":    cv2.getTrackbarPos("dark_s_max",    w),
        "dark_v_max":    cv2.getTrackbarPos("dark_v_max",    w),
        "erode_table":   cv2.getTrackbarPos("erode_table",   w),
        "morph_kernel":  cv2.getTrackbarPos("morph_kernel",  w),
    }

def get_contour_params():
    w = state["win_contour"]
    return {
        "min_abs_area":    cv2.getTrackbarPos("min_abs_area", w),
        "area_max":        cv2.getTrackbarPos("area_max",     w),
        "circularity_min": cv2.getTrackbarPos("circ_min",     w),
        "aspect_min":      cv2.getTrackbarPos("aspect_min",   w),
        "aspect_max":      cv2.getTrackbarPos("aspect_max",   w),
    }




def build_displays(image, table_quad, carpet_quad, mp, cp):
    ball_mask, hsv, pts, felt_h, felt_s, felt_v = build_mask(image, table_quad, mp)
    accepted, rejected = filter_contours(ball_mask, table_quad, cp)

    # Helper: draw both quads on any image
    def draw_quads(img):
        # Table quad in blue (expanded)
        cv2.polylines(img, [pts], True, (255, 0, 0), 2)
        # Carpet quad in yellow (original detection)
        if carpet_quad is not None:
            cv2.polylines(img, [carpet_quad], True, (0, 255, 255), 2)

    # ── VIEW_RESULT ────────────────────────────────────────────────────────────
    result_img = image.copy()
    for (x, y, bw, bh, bcx, bcy) in accepted:
        cv2.rectangle(result_img, (x, y), (x+bw, y+bh), (0, 255, 0), 2)
        cv2.circle(result_img, (bcx, bcy), 3, (0, 0, 255), -1)
        put_text(result_img, str(len([b for b in accepted if b[4] <= bcx])),
                 (x, y-5), scale=0.45)
    draw_quads(result_img)
    lines_r = [
        f"VIEW: RESULT  |  Balls detected: {len(accepted)}",
        f"Felt HSV: H={felt_h:.0f} S={felt_s:.0f} V={felt_v:.0f}",
        f"V=cycle view  N/P=image  S=save  Q=quit",
    ]
    for i, ln in enumerate(lines_r):
        put_text(result_img, ln, (10, 22 + i*22), scale=0.55)

    # ── VIEW_MASK ──────────────────────────────────────────────────────────────
    mask_img = cv2.cvtColor(ball_mask, cv2.COLOR_GRAY2BGR)
    for (x, y, bw, bh, bcx, bcy) in accepted:
        cv2.rectangle(mask_img, (x, y), (x+bw, y+bh), (0, 255, 0), 2)
    draw_quads(mask_img)
    put_text(mask_img, f"VIEW: MASK  |  white blobs = ball candidates", (10, 22), scale=0.55)
    put_text(mask_img, f"Green boxes = passing contour filters ({len(accepted)} balls)", (10, 44), scale=0.55)
    put_text(mask_img, f"Blue = table quad  Yellow = carpet quad", (10, 66), scale=0.55)

    # ── VIEW_CONTOURS ─────────────────────────────────────────────────────────
    contour_img = image.copy()
    reason_colors = {
        "tiny":         (80,  80,  80),
        "no perimeter": (80,  80,  80),
        "circ":         (0,   0,   255),
        "ar":           (0,   165, 255),
        "area small":   (255, 0,   255),
        "area large":   (255, 0,   100),
    }
    for (x, y, bw, bh, reason) in rejected:
        color = (80, 80, 80)
        for key, col in reason_colors.items():
            if reason.startswith(key):
                color = col
                break
        cv2.rectangle(contour_img, (x, y), (x+bw, y+bh), color, 1)
        put_text(contour_img, reason, (x, y-3), scale=0.35, thickness=1)
    for (x, y, bw, bh, bcx, bcy) in accepted:
        cv2.rectangle(contour_img, (x, y), (x+bw, y+bh), (0, 255, 0), 2)
        cv2.circle(contour_img, (bcx, bcy), 3, (255, 255, 0), 1)
    draw_quads(contour_img)

    legend = [
        (f"VIEW: CONTOURS  |  accepted={len(accepted)}  rejected={len(rejected)}", (255, 255, 255)),
        ("green  = accepted",                  (0,   255, 0)),
        ("red    = failed circularity",         (0,   0,   255)),
        ("orange = failed aspect ratio",        (0,   165, 255)),
        ("magenta= too small (area)",           (255, 0,   255)),
        ("grey   = tiny / noise",               (150, 150, 150)),
        ("blue   = table quad (expanded)",      (255, 0,   0)),    # <-- new
        ("yellow = carpet quad (felt only)",    (0,   255, 255)),  # <-- new
    ]
    for i, (txt, col) in enumerate(legend):
        cv2.putText(contour_img, txt, (10, 22 + i*20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(contour_img, txt, (10, 22 + i*20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)

    return ball_mask, result_img, mask_img, contour_img, len(accepted)


# ── Refresh the viewer window ─────────────────────────────────────────────────
def refresh(_=None):
    if state["image"] is None or state["table_quad"] is None:
        return

    mp = get_mask_params()
    cp = get_contour_params()

    _, result_img, mask_img, contour_img, n = build_displays(
        state["image"], state["table_quad"], state['carpet_quad'], mp, cp)

    views = [result_img, mask_img, contour_img]
    display = resize_for_display(views[state["view"]])
    cv2.imshow(state["win_view"], display)


def load_image(path):
    image = cv2.imread(path)
    if image is None:
        print(f"[WARN] Could not load: {path}")
        return
    state["image"]      = image

    detect_table_params = dict(
        border_expand  = 30,
        min_scan_scale = 45,   # × 0.01 → 0.30
        max_scan_scale = 126,  # × 0.01 → 1.80
        n_samples      = 200,
        inlier_thresh  = 2,
        min_offset     = 8,
        canny_low  = 30,
        canny_high = 100,
        method     = 0,
    )
    
    table_quad, carpet_quad, _, _      = detect_table(image, detect_table_params)
    state["table_quad"] = table_quad
    state['carpet_quad'] = carpet_quad
    status = "Table ✅" if table_quad is not None else "Table ❌ NOT FOUND"
    print(f"  {os.path.basename(path)}  —  {status}")
    cv2.setWindowTitle(state["win_view"],
        f"[ Viewer ]  {os.path.basename(path)}  |  "
        f"V=cycle  N/P=image  S=save  Q=quit")
    refresh()


def save_params():
    mp = get_mask_params()
    cp = get_contour_params()
    out = {**mp,
           "circularity_min": cp["circularity_min"] / 100.0,
           "aspect_min":      cp["aspect_min"]      / 100.0,
           "aspect_max":      cp["aspect_max"]      / 100.0,
           "area_min_pct":    cp["area_min_pct"]    / 100.0,
           "area_max_pct":    cp["area_max_pct"]    / 100.0,
           "min_abs_area":    cp["min_abs_area"],
           }
    with open("tuned_params.json", "w") as f:
        json.dump(out, f, indent=2)
    print("✅  Saved to tuned_params.json")
    print(json.dumps(out, indent=2))


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    # Collect images
    if len(sys.argv) > 1:
        path = sys.argv[1]
        if os.path.isdir(path):
            exts = (".jpg", ".jpeg", ".png")
            state["images"] = sorted([
                os.path.join(path, f) for f in os.listdir(path)
                if f.lower().endswith(exts)])
        else:
            state["images"] = [path]
    else:
        folder = "development_set"
        if os.path.isdir(folder):
            exts = (".jpg", ".jpeg", ".png")
            state["images"] = sorted([
                os.path.join(folder, f) for f in os.listdir(folder)
                if f.lower().endswith(exts)])
        else:
            print("Usage: python tuner.py <image_or_folder>")
            sys.exit(1)

    if not state["images"]:
        print("No images found!")
        sys.exit(1)

    print(f"Found {len(state['images'])} images\n")

    # ── Create windows ─────────────────────────────────────────────────────────
    cv2.namedWindow(state["win_view"],    cv2.WINDOW_NORMAL)
    cv2.namedWindow(state["win_mask"],    cv2.WINDOW_NORMAL)
    cv2.namedWindow(state["win_contour"], cv2.WINDOW_NORMAL)
    cv2.resizeWindow(state["win_mask"],    480, 400)
    cv2.resizeWindow(state["win_contour"], 480, 380)

    # ── Mask parameter trackbars ───────────────────────────────────────────────
    wm = state["win_mask"]
    mask_trackbars = [
        # name               window  default                          max   cb
        ("felt_h_margin", wm, MASK_DEFAULTS["felt_h_margin"],  30,  refresh),
        ("felt_s_margin", wm, MASK_DEFAULTS["felt_s_margin"],  120, refresh),
        ("felt_v_margin", wm, MASK_DEFAULTS["felt_v_margin"],  120, refresh),
        ("dark_s_max",    wm, MASK_DEFAULTS["dark_s_max"],     255, refresh),
        ("dark_v_max",    wm, MASK_DEFAULTS["dark_v_max"],     100, refresh),
        ("erode_table",   wm, MASK_DEFAULTS["erode_table"],    50,  refresh),
        ("morph_kernel",  wm, MASK_DEFAULTS["morph_kernel"],   20,  refresh),
    ]
    for nm, win, default, maxval, cb in mask_trackbars:
        cv2.createTrackbar(nm, win, default, maxval, cb)

    # ── Contour filter trackbars ───────────────────────────────────────────────
    wc = state["win_contour"]
    contour_trackbars = [
        ("min_abs_area", wc, CONTOUR_DEFAULTS["min_abs_area"],    2000, refresh),
        ("area_max",     wc, CONTOUR_DEFAULTS["area_max"],        20000, refresh),
        ("circ_min",     wc, CONTOUR_DEFAULTS["circularity_min"], 100,  refresh),
        ("aspect_min",   wc, CONTOUR_DEFAULTS["aspect_min"],      200,  refresh),
        ("aspect_max",   wc, CONTOUR_DEFAULTS["aspect_max"],      800,  refresh),
    ]
    for nm, win, default, maxval, cb in contour_trackbars:
        cv2.createTrackbar(nm, win, default, maxval, cb)

    # ── Load first image ───────────────────────────────────────────────────────
    load_image(state["images"][0])

    print("Controls:")
    print("  V   — cycle view: RESULT → MASK → CONTOURS")
    print("  N/P — next / previous image")
    print("  S   — save params to tuned_params.json")
    print("  Q   — quit\n")

    while True:
        key = cv2.waitKey(50) & 0xFF

        if key in (ord('q'), 27):
            break
        elif key == ord('s'):
            save_params()
        elif key == ord('v'):
            state["view"] = (state["view"] + 1) % 3
            print(f"  View → {VIEW_LABELS[state['view']]}")
            refresh()
        elif key == ord('n'):
            state["image_idx"] = (state["image_idx"] + 1) % len(state["images"])
            load_image(state["images"][state["image_idx"]])
        elif key == ord('p'):
            state["image_idx"] = (state["image_idx"] - 1) % len(state["images"])
            load_image(state["images"][state["image_idx"]])

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()