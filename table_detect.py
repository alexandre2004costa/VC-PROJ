"""
test_detect_table.py
────────────────────
Standalone tester for the detect_table + detect_table_edges pipeline.
Features a live trackbar panel so every parameter can be tuned in real time.

Controls:
  V        — cycle view  (RESULT → MASK → EDGES → SCAN DEBUG)
  N / →    — next image
  P / ←    — previous image
  S        — save current view as PNG
  Q / Esc  — quit

Trackbars (live, no key needed):
  border_expand   — fallback fixed expansion when scan fails
  min_scan        — skip hits closer than this to the carpet edge
  max_scan        — how far outward each ray travels
  n_samples       — number of rays cast per edge
  inlier_thresh   — RANSAC: how close a hit must be to the winning offset
  min_offset      — RANSAC: minimum accepted offset from carpet edge

Usage:
  python test_detect_table.py                     # uses current directory
  python test_detect_table.py path/to/images      # uses given folder
  python test_detect_table.py img1.jpg img2.jpg   # explicit files
"""

import sys
import os
import glob
import cv2
import numpy as np


# ── tuneable defaults ──────────────────────────────────────────────────────────
DEFAULTS = dict(
    border_expand  = 30,
    min_scan       = 5,
    max_scan       = 80,
    n_samples      = 20,
    inlier_thresh  = 4,
    min_offset     = 8,
)

WINDOW      = "detect_table_tester"
CTRL_WINDOW = "controls"

def detect_carpet_quad(mask):
    """
    Fits a precise 4-sided quad to the carpet mask by:
    1. Finding all white (felt) edge pixels on each of the 4 sides
    2. Fitting a line through them using RANSAC-style robust fitting
    3. Intersecting the 4 lines to get clean corners

    This avoids approxPolyDP which gets distorted by pocket holes
    and hull irregularities.
    """
    h, w = mask.shape[:2]

    # Get all white pixel coordinates
    ys, xs = np.where(mask > 0)
    if len(xs) < 100:
        return None

    points = np.column_stack([xs, ys]).astype(np.float64)

    def fit_edge_ransac(pts, axis, take_max, band_frac=0.15,
                        n_iter=200, inlier_thresh=4):
        """
        Fits a line to the outermost edge pixels on one side.

        axis=0 → left/right edges (vary in Y, fit X = f(Y))
        axis=1 → top/bottom edges (vary in X, fit Y = f(X))
        take_max → True for right/bottom edge, False for left/top

        Strategy:
        - Take only pixels in the outer band (band_frac of image size)
          to focus on the actual edge, not the interior
        - RANSAC: pick 2 random points, fit a line, count inliers
        - Refine with least squares on all inliers
        """
        other = 1 - axis  # the axis we're fitting along

        # Focus on the outer band of pixels on this side
        vals      = pts[:, axis]
        band_size = (vals.max() - vals.min()) * band_frac
        if take_max:
            band_mask = vals >= (vals.max() - band_size)
        else:
            band_mask = vals <= (vals.min() + band_size)

        band_pts = pts[band_mask]
        if len(band_pts) < 10:
            band_pts = pts  # fallback: use all points

        best_line    = None
        best_inliers = 0

        for _ in range(n_iter):
            idx  = np.random.choice(len(band_pts), 2, replace=False)
            p1, p2 = band_pts[idx[0]], band_pts[idx[1]]

            # Skip if the two points are too close together
            if abs(p2[other] - p1[other]) < 5:
                continue

            # Fit line: axis_val = slope * other_val + intercept
            slope     = (p2[axis] - p1[axis]) / (p2[other] - p1[other])
            intercept = p1[axis] - slope * p1[other]

            # Count inliers: points close to this line
            predicted = slope * band_pts[:, other] + intercept
            dists     = np.abs(band_pts[:, axis] - predicted)
            n_inliers = np.sum(dists <= inlier_thresh)

            if n_inliers > best_inliers:
                best_inliers = n_inliers
                best_line    = (slope, intercept)

        if best_line is None:
            return None

        # Refine: refit using all inliers across ALL points (not just band)
        slope, intercept = best_line
        predicted = slope * pts[:, other] + intercept
        dists     = np.abs(pts[:, axis] - predicted)
        inlier_mask = dists <= inlier_thresh * 2  # slightly looser for refine
        if np.sum(inlier_mask) < 5:
            return None

        inlier_pts = pts[inlier_mask]
        # Least-squares refit
        A = np.column_stack([inlier_pts[:, other], np.ones(len(inlier_pts))])
        b = inlier_pts[:, axis]
        result, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        slope, intercept = result

        # Return as (point_on_line, direction_vector) for intersection math
        if axis == 1:  # top/bottom: Y = slope*X + intercept
            # direction along X axis
            pt  = np.array([0.0,          intercept])
            pt2 = np.array([1.0,          slope + intercept])
        else:           # left/right: X = slope*Y + intercept
            # direction along Y axis
            pt  = np.array([intercept,    0.0])
            pt2 = np.array([slope + intercept, 1.0])

        direction = pt2 - pt
        direction = direction / np.linalg.norm(direction)
        return pt, direction

    def line_intersect(p1, d1, p2, d2):
        cross = d1[0]*d2[1] - d1[1]*d2[0]
        if abs(cross) < 1e-10:
            return None
        diff = p2 - p1
        t    = (diff[0]*d2[1] - diff[1]*d2[0]) / cross
        return p1 + t * d1

    # Fit all 4 edges
    top    = fit_edge_ransac(points, axis=1, take_max=False)   # top: min Y
    bottom = fit_edge_ransac(points, axis=1, take_max=True)    # bottom: max Y
    left   = fit_edge_ransac(points, axis=0, take_max=False)   # left: min X
    right  = fit_edge_ransac(points, axis=0, take_max=True)    # right: max X

    if any(e is None for e in [top, bottom, left, right]):
        return None

    # Corners = intersections of adjacent edge lines
    # top-left, top-right, bottom-right, bottom-left
    tl = line_intersect(top[0],    top[1],    left[0],   left[1])
    tr = line_intersect(top[0],    top[1],    right[0],  right[1])
    br = line_intersect(bottom[0], bottom[1], right[0],  right[1])
    bl = line_intersect(bottom[0], bottom[1], left[0],   left[1])

    if any(c is None for c in [tl, tr, br, bl]):
        return None

    quad = np.array([tl, tr, br, bl], dtype=np.int32).reshape(-1, 1, 2)
    return quad

def get_blue_mask(hsv):
    """
    Multi-pass blue mask to handle broadcast lighting variation.
    Corners are often darker/shadowed so we need a wider V range.
    """
    # Main felt: well-lit centre
    mask1 = cv2.inRange(hsv,
        np.array([90, 80,  40]),   # wider H, lower S, lower V
        np.array([130, 255, 255]))

    # Shadow zones: darker blue near corners/cushions
    mask2 = cv2.inRange(hsv,
        np.array([90, 40, 20]),    # very low S and V — shadowed felt
        np.array([130, 180, 120]))

    combined = cv2.bitwise_or(mask1, mask2)

    # Remove low-saturation blobs that sneak in from mask2
    # by requiring some connectivity with mask1
    kernel_big = np.ones((15, 15), np.uint8)
    mask1_dilated = cv2.dilate(mask1, kernel_big)
    combined = cv2.bitwise_and(combined, mask1_dilated)

    return combined


# ══════════════════════════════════════════════════════════════════════════════
# RANSAC line fitter
# ══════════════════════════════════════════════════════════════════════════════

def fit_line_ransac(points, normal, carpet_mid,
                    inlier_thresh_px=4, min_offset_px=8, min_scan_px=5,
                    n_iter=100):
    """
    Finds the outward offset (along `normal`) supported by the most hit points.

    - Skips candidates closer than min_scan_px  (too close to carpet)
    - Skips the winner if it is closer than min_offset_px after refinement
    - Returns the refined mean offset, or None if nothing valid found.
    """
    if len(points) < 2:
        return None

    offsets = np.array([np.dot(p - carpet_mid, normal) for p in points])

    # Only consider candidates beyond min_scan_px
    valid_mask    = offsets >= min_scan_px
    valid_offsets = offsets[valid_mask]

    if len(valid_offsets) == 0:
        return None

    best_offset  = None
    best_inliers = 0

    for _ in range(n_iter):
        candidate = float(np.random.choice(valid_offsets))
        inliers   = int(np.sum(np.abs(offsets - candidate) <= inlier_thresh_px))
        if inliers > best_inliers:
            best_inliers = inliers
            best_offset  = candidate

    if best_offset is None:
        return None

    # Refine: mean of all inliers around the winner
    inlier_mask = np.abs(offsets - best_offset) <= inlier_thresh_px
    best_offset = float(np.mean(offsets[inlier_mask]))

    if best_offset < min_offset_px:
        return None

    return best_offset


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


def detect_table_edges(image, approx_carpet,
                        min_scan_px=5, max_scan_px=80, n_samples=20,
                        min_offset_px=8, inlier_thresh_px=4):
    hsv          = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h_img, w_img = image.shape[:2]
    pts          = approx_carpet.reshape(-1, 2).astype(np.float64)
    n            = len(pts)
    centroid     = pts.mean(axis=0)

    def outward_normal(p1, p2):
        edge   = p2 - p1
        length = np.linalg.norm(edge)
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
    debug_rays   = []

    for i in range(n):
        p1         = pts[i]
        p2         = pts[(i + 1) % n]
        normal     = outward_normal(p1, p2)
        edge_dir   = (p2 - p1) / np.linalg.norm(p2 - p1)
        carpet_mid = (p1 + p2) / 2

        transition_pts = []
        edge_rays      = []

        for j in range(n_samples):
            t      = j / max(n_samples - 1, 1)
            sample = p1 + t * (p2 - p1)
            hit    = None

            for step in range(1, max_scan_px + 1):
                probe  = sample + normal * step
                px, py = int(round(probe[0])), int(round(probe[1]))
                if not is_table_zone(px, py):
                    # Only count as a hit if beyond min_scan threshold
                    if step > min_scan_px:
                        hit = probe - normal
                    break

            edge_rays.append((sample, hit))
            if hit is not None:
                transition_pts.append(hit)

        debug_rays.append(edge_rays)

        best_offset = fit_line_ransac(
            transition_pts, normal, carpet_mid,
            inlier_thresh_px = inlier_thresh_px,
            min_offset_px    = min_offset_px,
            min_scan_px      = min_scan_px,
        )

        if best_offset is None:
            fitted_lines.append(None)   # signal: this edge failed
        else:
            new_anchor = carpet_mid + normal * best_offset
            fitted_lines.append((new_anchor, edge_dir))

    # If any edge failed, fall back entirely
    if any(fl is None for fl in fitted_lines):
        return None, debug_rays

    new_pts = []
    for i in range(4):
        p1, d1 = fitted_lines[i]
        p2, d2 = fitted_lines[(i + 1) % 4]
        pt = line_intersect(p1, d1, p2, d2)
        if pt is None:
            return None, debug_rays
        new_pts.append(pt)

    return np.array(new_pts, dtype=np.int32).reshape(-1, 1, 2), debug_rays


def detect_table(image, params):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # ── Step 1: multi-pass mask ────────────────────────────────────────────────
    mask = get_blue_mask(hsv)

    kernel = np.ones((7, 7), np.uint8)     # slightly bigger kernel helps corners
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=1)

    # ── Step 2: find best contour (unchanged) ──────────────────────────────────
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, mask, []

    h, w   = image.shape[:2]
    cx, cy = w // 2, h // 2

    best_contour = None
    best_score   = -float('inf')

    for c in contours:
        area = cv2.contourArea(c)
        if area < 8000:
            continue
        hull      = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            continue
        if float(area) / hull_area < 0.6:   # loosened from 0.75 — corners cause dips
            continue
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        x     = int(M["m10"] / M["m00"])
        y     = int(M["m01"] / M["m00"])
        dist  = np.sqrt((x - cx)**2 + (y - cy)**2)
        score = area - dist * 100
        if score > best_score:
            best_score   = score
            best_contour = c

    if best_contour is None:
        return None, None, mask, []

    # ── Step 3: fill convex hull → re-extract contour ─────────────────────────
    # This recovers corner dropouts: draw the hull as a filled white region,
    # then find its contour — gives a clean, gap-free outline of the felt area
    hull = cv2.convexHull(best_contour)
    hull_mask = np.zeros_like(mask)
    cv2.fillPoly(hull_mask, [hull], 255)

    # Intersect with a dilated version of the original mask to avoid
    # pulling in background blobs that happen to be inside the hull
    mask_dilated = cv2.dilate(mask, np.ones((21, 21), np.uint8))
    hull_mask    = cv2.bitwise_and(hull_mask, mask_dilated)

    # Re-find the single clean contour from the filled hull
    contours2, _ = cv2.findContours(hull_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours2:
        return None, None, mask, []
    best_contour = max(contours2, key=cv2.contourArea)

    # ── Step 4: approximate to 4 points (unchanged) ───────────────────────────
    hull2         = cv2.convexHull(best_contour)
    peri          = cv2.arcLength(hull2, True)
    approx_carpet = None

    for i in range(1, 100):
        epsilon     = (i * 0.005) * peri
        approx_temp = cv2.approxPolyDP(hull2, epsilon, True)
        if len(approx_temp) == 4:
            approx_carpet = approx_temp
            break
        elif len(approx_temp) < 4:
            break

    if approx_carpet is None or len(approx_carpet) != 4:
        rect          = cv2.minAreaRect(hull2)
        box           = cv2.boxPoints(rect)
        approx_carpet = np.int32(box).reshape(-1, 1, 2)

    # ── Step 5: scan for real table edges (unchanged) ─────────────────────────
    approx_expanded, debug_rays = detect_table_edges(
        image, approx_carpet,
        min_scan_px      = params['min_scan'],
        max_scan_px      = params['max_scan'],
        n_samples        = params['n_samples'],
        min_offset_px    = params['min_offset'],
        inlier_thresh_px = params['inlier_thresh'],
    )

    if approx_expanded is None:
        approx_expanded = expand_polygon(approx_carpet, params['border_expand'])

    return approx_expanded, approx_carpet, mask, debug_rays


# ══════════════════════════════════════════════════════════════════════════════
# View builders
# ══════════════════════════════════════════════════════════════════════════════

VIEW_NAMES = ["RESULT", "MASK", "EDGES", "SCAN DEBUG"]


def put_text(img, text, pos, scale=0.52, color=(255, 255, 255), thickness=1):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color,     thickness)


def build_views(image, params):
    table_quad, carpet_quad, mask, debug_rays = detect_table(image, params)

    def draw_quads(img):
        if table_quad  is not None:
            cv2.polylines(img, [table_quad],  True, (255,   0,   0), 2)
        if carpet_quad is not None:
            cv2.polylines(img, [carpet_quad], True, (0,   255, 255), 2)

    status = (f"border={params['border_expand']}  min_scan={params['min_scan']}  "
              f"max_scan={params['max_scan']}  samples={params['n_samples']}  "
              f"inlier={params['inlier_thresh']}  min_off={params['min_offset']}")

    # ── RESULT ─────────────────────────────────────────────────────────────────
    result = image.copy()
    draw_quads(result)
    put_text(result, "VIEW: RESULT  |  Blue=table quad   Yellow=carpet quad", (10, 22))
    put_text(result, status, (10, 44), scale=0.42, color=(200, 200, 200))
    put_text(result, "V=view  N/P=img  S=save  Q=quit  |  tune via trackbar window", (10, 64), scale=0.42)

    # ── MASK ───────────────────────────────────────────────────────────────────
    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    draw_quads(mask_bgr)
    put_text(mask_bgr, "VIEW: MASK  |  white=felt detected  Blue=table  Yellow=carpet", (10, 22))
    put_text(mask_bgr, status, (10, 44), scale=0.42, color=(200, 200, 200))

    # ── EDGES ──────────────────────────────────────────────────────────────────
    edges = image.copy()
    if carpet_quad is not None:
        ov = edges.copy()
        cv2.fillPoly(ov, [carpet_quad], (180, 120, 40))
        cv2.addWeighted(ov, 0.25, edges, 0.75, 0, edges)
    if table_quad is not None:
        ov2 = edges.copy()
        cv2.fillPoly(ov2, [table_quad], (40, 40, 200))
        cv2.addWeighted(ov2, 0.15, edges, 0.85, 0, edges)
    draw_quads(edges)
    put_text(edges, "VIEW: EDGES  |  carpet=brown fill  table=blue fill", (10, 22))
    put_text(edges, status, (10, 44), scale=0.42, color=(200, 200, 200))

    # ── SCAN DEBUG ─────────────────────────────────────────────────────────────
    scan_dbg    = image.copy()
    edge_colors = [(0, 200, 255), (255, 100, 0), (0, 255, 100), (200, 0, 255)]
    for edge_idx, edge_rays in enumerate(debug_rays):
        col = edge_colors[edge_idx % len(edge_colors)]
        for (sample, hit) in edge_rays:
            sx, sy = int(round(sample[0])), int(round(sample[1]))
            cv2.circle(scan_dbg, (sx, sy), 2, col, -1)
            if hit is not None:
                hx, hy = int(round(hit[0])), int(round(hit[1]))
                cv2.line(scan_dbg, (sx, sy), (hx, hy), col, 1)
                cv2.circle(scan_dbg, (hx, hy), 3, (0, 255, 0), -1)
    draw_quads(scan_dbg)
    put_text(scan_dbg, "VIEW: SCAN DEBUG  |  coloured rays per edge  green=transition hit", (10, 22))
    put_text(scan_dbg, status, (10, 44), scale=0.42, color=(200, 200, 200))

    return result, mask_bgr, edges, scan_dbg


# ══════════════════════════════════════════════════════════════════════════════
# Trackbar helpers
# ══════════════════════════════════════════════════════════════════════════════

def create_controls():
    cv2.namedWindow(CTRL_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CTRL_WINDOW, 500, 260)

    # (trackbar label, default value, max value)
    bars = [
        ("border_expand",  DEFAULTS['border_expand'],  150),
        ("min_scan",       DEFAULTS['min_scan'],        100),
        ("max_scan",       DEFAULTS['max_scan'],        200),
        ("n_samples",      DEFAULTS['n_samples'],        80),
        ("inlier_thresh",  DEFAULTS['inlier_thresh'],    30),
        ("min_offset",     DEFAULTS['min_offset'],      100),
    ]
    for name, default, maxval in bars:
        cv2.createTrackbar(name, CTRL_WINDOW, default, maxval, lambda x: None)


def read_params():
    p = {name: cv2.getTrackbarPos(name, CTRL_WINDOW) for name in DEFAULTS}
    # Guard: min_scan must be strictly less than max_scan
    p['min_scan'] = max(1, p['min_scan'])
    p['max_scan'] = max(p['min_scan'] + 1, p['max_scan'])
    p['n_samples'] = max(2, p['n_samples'])
    return p


# ══════════════════════════════════════════════════════════════════════════════
# Image collection
# ══════════════════════════════════════════════════════════════════════════════

def collect_images(args):
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
    if not args:
        paths = []
        for e in exts:
            paths += glob.glob(e)
        return sorted(paths)
    if len(args) == 1 and os.path.isdir(args[0]):
        paths = []
        for e in exts:
            paths += glob.glob(os.path.join(args[0], e))
        return sorted(paths)
    return [a for a in args if os.path.isfile(a)]


# ══════════════════════════════════════════════════════════════════════════════
# Main loop
# ══════════════════════════════════════════════════════════════════════════════

def main():
    image_paths = collect_images(sys.argv[1:])
    if not image_paths:
        print("No images found. Pass a folder or filenames as arguments.")
        sys.exit(1)

    print(f"Found {len(image_paths)} image(s).")
    print("Tune all parameters live in the 'controls' window.")
    print("Keys: V=cycle view  N/P=next/prev  S=save  Q=quit")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 720)
    create_controls()

    img_idx     = 0
    view_idx    = 0
    views       = None
    last_params = None
    image       = cv2.imread(image_paths[0])

    while True:
        params = read_params()

        # Rebuild whenever params change (trackbar moved) or image changed
        if params != last_params:
            views       = build_views(image, params)
            last_params = params.copy()

        display = views[view_idx]
        title   = (f"[{img_idx+1}/{len(image_paths)}] "
                   f"{os.path.basename(image_paths[img_idx])} — {VIEW_NAMES[view_idx]}")
        cv2.setWindowTitle(WINDOW, title)
        cv2.imshow(WINDOW, display)

        key = cv2.waitKey(30) & 0xFF

        if key in (ord('q'), 27):
            break

        elif key == ord('v'):
            view_idx = (view_idx + 1) % len(VIEW_NAMES)

        elif key in (ord('n'), 83):
            img_idx     = (img_idx + 1) % len(image_paths)
            image       = cv2.imread(image_paths[img_idx])
            last_params = None
            print(f"[{img_idx+1}/{len(image_paths)}] {os.path.basename(image_paths[img_idx])}")

        elif key in (ord('p'), 81):
            img_idx     = (img_idx - 1) % len(image_paths)
            image       = cv2.imread(image_paths[img_idx])
            last_params = None
            print(f"[{img_idx+1}/{len(image_paths)}] {os.path.basename(image_paths[img_idx])}")

        elif key == ord('s'):
            fname = (f"save_{os.path.splitext(os.path.basename(image_paths[img_idx]))[0]}"
                     f"_{VIEW_NAMES[view_idx].replace(' ', '_')}.png")
            cv2.imwrite(fname, views[view_idx])
            print(f"Saved: {fname}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()