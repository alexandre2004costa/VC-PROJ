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
from table import detect_table
from ball import get_expected_ball_area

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
    "area_min_pct":    40,   # stored as int, real = /100
    "area_max_pct":    250,  # stored as int, real = /100
    "circularity_min": 35,   # stored as int, real = /100
    "aspect_min":      25,   # stored as int, real = /100
    "aspect_max":      400,  # stored as int, real = /100
    "min_abs_area":    30,   # absolute pixel area floor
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
        "area_min_pct":    cv2.getTrackbarPos("area_min_pct",    w),
        "area_max_pct":    cv2.getTrackbarPos("area_max_pct",    w),
        "circularity_min": cv2.getTrackbarPos("circ_min",        w),
        "aspect_min":      cv2.getTrackbarPos("aspect_min",      w),
        "aspect_max":      cv2.getTrackbarPos("aspect_max",      w),
        "min_abs_area":    cv2.getTrackbarPos("min_abs_area",    w),
    }


# ── Stage 1: build the binary ball mask ───────────────────────────────────────
def build_mask(image, table_quad, mp):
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


# ── Stage 2: filter contours ──────────────────────────────────────────────────
def filter_contours(ball_mask, table_quad, cp):
    """
    Returns:
      accepted  — list of (x,y,w,h,cx,cy,expected_diam)
      rejected  — list of (x,y,w,h, reason_string)
    """
    contours, _ = cv2.findContours(ball_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    circ_min   = cp["circularity_min"] / 100.0
    ar_min     = cp["aspect_min"]      / 100.0
    ar_max     = cp["aspect_max"]      / 100.0

    accepted, rejected = [], []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        x, y, bw, bh = cv2.boundingRect(cnt)

        # Absolute floor
        if area < cp["min_abs_area"]:
            rejected.append((x, y, bw, bh, "tiny"))
            continue

        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            rejected.append((x, y, bw, bh, "no perimeter"))
            continue

        circularity = (4 * np.pi * area) / (perimeter ** 2)
        if circularity < circ_min:
            rejected.append((x, y, bw, bh, f"circ={circularity:.2f}"))
            continue

        ar = bw / bh if bh > 0 else 0
        if ar < ar_min or ar > ar_max:
            rejected.append((x, y, bw, bh, f"ar={ar:.2f}"))
            continue

        bcx, bcy = x + bw // 2, y + bh // 2
        expected_area, expected_diam = get_expected_ball_area(bcx, bcy, table_quad)
        area_min_thresh = expected_area * (cp["area_min_pct"] / 100.0)
        area_max_thresh = expected_area * (cp["area_max_pct"] / 100.0)

        if area < area_min_thresh:
            rejected.append((x, y, bw, bh, f"area small {area:.0f}<{area_min_thresh:.0f}"))
            continue
        if area > area_max_thresh:
            rejected.append((x, y, bw, bh, f"area large {area:.0f}>{area_max_thresh:.0f}"))
            continue

        accepted.append((x, y, bw, bh, bcx, bcy, expected_diam))

    return accepted, rejected


# ── Build the three possible display images ────────────────────────────────────
def build_displays(image, table_quad, mp, cp):
    ball_mask, hsv, pts, felt_h, felt_s, felt_v = build_mask(image, table_quad, mp)
    accepted, rejected = filter_contours(ball_mask, table_quad, cp)

    # ── VIEW_RESULT ────────────────────────────────────────────────────────────
    result_img = image.copy()
    for (x, y, bw, bh, bcx, bcy, exp_diam) in accepted:
        cv2.rectangle(result_img, (x, y), (x+bw, y+bh), (0, 255, 0), 2)
        cv2.circle(result_img, (bcx, bcy), max(1, int(exp_diam/2)), (255,255,0), 1)
        put_text(result_img, str(len([b for b in accepted if b[4] <= bcx])),
                 (x, y-5), scale=0.45)
    cv2.polylines(result_img, [pts], True, (255, 0, 0), 2)
    # Info overlay
    lines_r = [
        f"VIEW: RESULT  |  Balls detected: {len(accepted)}",
        f"Felt HSV: H={felt_h:.0f} S={felt_s:.0f} V={felt_v:.0f}",
        f"V=cycle view  N/P=image  S=save  Q=quit",
    ]
    for i, ln in enumerate(lines_r):
        put_text(result_img, ln, (10, 22 + i*22), scale=0.55)

    # ── VIEW_MASK ──────────────────────────────────────────────────────────────
    mask_img = cv2.cvtColor(ball_mask, cv2.COLOR_GRAY2BGR)
    # Overlay accepted boxes in green on the mask
    for (x, y, bw, bh, bcx, bcy, _) in accepted:
        cv2.rectangle(mask_img, (x, y), (x+bw, y+bh), (0, 255, 0), 2)
    put_text(mask_img, f"VIEW: MASK  |  white blobs = ball candidates", (10, 22), scale=0.55)
    put_text(mask_img, f"Green boxes = passing contour filters ({len(accepted)} balls)", (10, 44), scale=0.55)

    # ── VIEW_CONTOURS ─────────────────────────────────────────────────────────
    # Show ALL contours color-coded by rejection reason
    contour_img = image.copy()
    # Rejected blobs
    reason_colors = {
        "tiny":         (80,  80,  80),   # dark grey
        "no perimeter": (80,  80,  80),
        "circ":         (0,   0,   255),  # red  = failed circularity
        "ar":           (0,   165, 255),  # orange = failed aspect ratio
        "area small":   (255, 0,   255),  # magenta = too small
        "area large":   (255, 0,   100),  # pink = too large
    }
    for (x, y, bw, bh, reason) in rejected:
        # Pick color by reason prefix
        color = (80, 80, 80)
        for key, col in reason_colors.items():
            if reason.startswith(key):
                color = col
                break
        cv2.rectangle(contour_img, (x, y), (x+bw, y+bh), color, 1)
        put_text(contour_img, reason, (x, y-3), scale=0.35, thickness=1)

    # Accepted blobs on top in green
    for (x, y, bw, bh, bcx, bcy, exp_diam) in accepted:
        cv2.rectangle(contour_img, (x, y), (x+bw, y+bh), (0, 255, 0), 2)
        cv2.circle(contour_img, (bcx, bcy), max(1, int(exp_diam/2)), (255,255,0), 1)

    cv2.polylines(contour_img, [pts], True, (255, 0, 0), 2)

    # Legend
    legend = [
        (f"VIEW: CONTOURS  |  accepted={len(accepted)}  rejected={len(rejected)}",  (255,255,255)),
        ("green  = accepted",              (0,   255, 0)),
        ("red    = failed circularity",    (0,   0,   255)),
        ("orange = failed aspect ratio",   (0,   165, 255)),
        ("magenta= too small (area)",      (255, 0,   255)),
        ("grey   = tiny / noise",          (150, 150, 150)),
    ]
    for i, (txt, col) in enumerate(legend):
        cv2.putText(contour_img, txt, (10, 22 + i*20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 3)
        cv2.putText(contour_img, txt, (10, 22 + i*20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col,   1)

    return ball_mask, result_img, mask_img, contour_img, len(accepted)


# ── Refresh the viewer window ─────────────────────────────────────────────────
def refresh(_=None):
    if state["image"] is None or state["table_quad"] is None:
        return

    mp = get_mask_params()
    cp = get_contour_params()

    _, result_img, mask_img, contour_img, n = build_displays(
        state["image"], state["table_quad"], mp, cp)

    views = [result_img, mask_img, contour_img]
    display = resize_for_display(views[state["view"]])
    cv2.imshow(state["win_view"], display)


def load_image(path):
    image = cv2.imread(path)
    if image is None:
        print(f"[WARN] Could not load: {path}")
        return
    state["image"]      = image
    table_quad, _       = detect_table(image)
    state["table_quad"] = table_quad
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
        ("min_abs_area", wc, CONTOUR_DEFAULTS["min_abs_area"],    500, refresh),
        ("area_min_pct", wc, CONTOUR_DEFAULTS["area_min_pct"],    200, refresh),
        ("area_max_pct", wc, CONTOUR_DEFAULTS["area_max_pct"],    800, refresh),
        ("circ_min",     wc, CONTOUR_DEFAULTS["circularity_min"], 100, refresh),
        ("aspect_min",   wc, CONTOUR_DEFAULTS["aspect_min"],      200, refresh),
        ("aspect_max",   wc, CONTOUR_DEFAULTS["aspect_max"],      800, refresh),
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