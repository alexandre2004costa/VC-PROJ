"""
test_detect_table.py
────────────────────
Standalone tester for the detect_table + detect_table_edges pipeline.

Controls:
  V          — cycle view  (RESULT → MASK → EDGES → SCAN_DEBUG)
  N / →      — next image
  P / ←      — previous image
  +  / =     — increase border_expand_px by 5
  -          — decrease border_expand_px by 5
  [  / ]     — decrease / increase max_scan_px by 5
  S          — save current view as PNG
  Q / Esc    — quit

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
DEFAULT_BORDER_EXPAND_PX = 30
DEFAULT_MAX_SCAN_PX      = 80
N_SAMPLES                = 20


# ══════════════════════════════════════════════════════════════════════════════
# Core detection (paste your latest versions here, or import from your module)
# ══════════════════════════════════════════════════════════════════════════════

def expand_polygon(approx, expand_px):
    pts = approx.reshape(-1, 2).astype(np.float64)
    n = len(pts)
    centroid = pts.mean(axis=0)

    offset_edges = []
    for i in range(n):
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        edge = p2 - p1
        length = np.linalg.norm(edge)
        if length == 0:
            continue
        edge_dir = edge / length
        normal = np.array([-edge_dir[1], edge_dir[0]])
        mid = (p1 + p2) / 2
        if np.dot(normal, mid - centroid) < 0:
            normal = -normal
        p1_off = p1 + normal * expand_px
        offset_edges.append((p1_off, edge_dir))

    def line_intersect(p1, d1, p2, d2):
        cross = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(cross) < 1e-10:
            return None
        diff = p2 - p1
        t = (diff[0] * d2[1] - diff[1] * d2[0]) / cross
        return p1 + t * d1

    new_pts = []
    for i in range(len(offset_edges)):
        p1, d1 = offset_edges[i]
        p2, d2 = offset_edges[(i + 1) % len(offset_edges)]
        pt = line_intersect(p1, d1, p2, d2)
        if pt is not None:
            new_pts.append(pt)

    return np.array(new_pts, dtype=np.int32).reshape(-1, 1, 2)


def detect_table_edges(image, approx_carpet, max_scan_px=80, n_samples=20):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h_img, w_img = image.shape[:2]
    pts = approx_carpet.reshape(-1, 2).astype(np.float64)
    n = len(pts)
    centroid = pts.mean(axis=0)

    def outward_normal(p1, p2):
        edge = p2 - p1
        length = np.linalg.norm(edge)
        if length == 0:
            return np.array([0.0, 0.0])
        edge_dir = edge / length
        normal = np.array([-edge_dir[1], edge_dir[0]])
        mid = (p1 + p2) / 2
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
        cross = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(cross) < 1e-10:
            return None
        diff = p2 - p1
        t = (diff[0] * d2[1] - diff[1] * d2[0]) / cross
        return p1 + t * d1

    fitted_lines  = []
    # debug info: list of (sample_point, hit_point or None) per edge
    debug_rays    = []

    for i in range(n):
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        normal   = outward_normal(p1, p2)
        edge_dir = (p2 - p1) / np.linalg.norm(p2 - p1)

        transition_pts = []
        edge_rays      = []

        for j in range(n_samples):
            t      = j / (n_samples - 1)
            sample = p1 + t * (p2 - p1)
            hit    = None

            for step in range(1, max_scan_px + 1):
                probe = sample + normal * step
                px, py = int(round(probe[0])), int(round(probe[1]))
                if not is_table_zone(px, py):
                    hit = probe - normal
                    break

            edge_rays.append((sample, hit))
            if hit is not None:
                transition_pts.append(hit)

        debug_rays.append(edge_rays)

        if len(transition_pts) < 2:
            fitted_lines.append((p1.copy(), edge_dir.copy()))
            continue

        tp       = np.array(transition_pts)
        mean_pt  = tp.mean(axis=0)
        centered = tp - mean_pt
        _, _, vt = np.linalg.svd(centered)
        fit_dir  = vt[0]
        if np.dot(fit_dir, edge_dir) < 0:
            fit_dir = -fit_dir

        fitted_lines.append((mean_pt, fit_dir))

    if len(fitted_lines) != 4:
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


def detect_table(image, border_expand_px=30, max_scan_px=80):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_blue = np.array([95, 140,  60])
    upper_blue = np.array([125, 255, 255])
    mask       = cv2.inRange(hsv, lower_blue, upper_blue)

    kernel = np.ones((5, 5), np.uint8)
    mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)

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
        if float(area) / hull_area < 0.75:
            continue
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        x    = int(M["m10"] / M["m00"])
        y    = int(M["m01"] / M["m00"])
        dist = np.sqrt((x - cx)**2 + (y - cy)**2)
        score = area - dist * 100
        if score > best_score:
            best_score   = score
            best_contour = c

    if best_contour is None:
        return None, None, mask, []

    hull         = cv2.convexHull(best_contour)
    peri         = cv2.arcLength(hull, True)
    approx_carpet = None

    for i in range(1, 100):
        epsilon     = (i * 0.005) * peri
        approx_temp = cv2.approxPolyDP(hull, epsilon, True)
        if len(approx_temp) == 4:
            approx_carpet = approx_temp
            break
        elif len(approx_temp) < 4:
            break

    if approx_carpet is None or len(approx_carpet) != 4:
        rect          = cv2.minAreaRect(hull)
        box           = cv2.boxPoints(rect)
        approx_carpet = np.int32(box).reshape(-1, 1, 2)

    approx_expanded, debug_rays = detect_table_edges(
        image, approx_carpet, max_scan_px=max_scan_px, n_samples=N_SAMPLES
    )

    if approx_expanded is None:
        approx_expanded = expand_polygon(approx_carpet, border_expand_px)

    return approx_expanded, approx_carpet, mask, debug_rays


# ══════════════════════════════════════════════════════════════════════════════
# View builders
# ══════════════════════════════════════════════════════════════════════════════

VIEW_NAMES = ["RESULT", "MASK", "EDGES", "SCAN DEBUG"]

def put_text(img, text, pos, scale=0.55, color=(255, 255, 255), thickness=1):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), thickness+2)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color,   thickness)


def build_views(image, border_expand_px, max_scan_px):
    table_quad, carpet_quad, mask, debug_rays = detect_table(
        image, border_expand_px=border_expand_px, max_scan_px=max_scan_px
    )

    h, w = image.shape[:2]

    def draw_quads(img):
        if table_quad is not None:
            cv2.polylines(img, [table_quad],  True, (255,   0,   0), 2)   # blue  = table
        if carpet_quad is not None:
            cv2.polylines(img, [carpet_quad], True, (0,   255, 255), 2)   # yellow = carpet

    # ── RESULT ─────────────────────────────────────────────────────────────────
    result = image.copy()
    draw_quads(result)
    lines = [
        f"VIEW: RESULT   [border={border_expand_px}px  scan={max_scan_px}px]",
        f"Blue = table quad   Yellow = carpet quad",
        f"V=view  N/P=img  +/-=border  [/]=scan  S=save  Q=quit",
    ]
    for i, ln in enumerate(lines):
        put_text(result, ln, (10, 22 + i * 22))

    # ── MASK ───────────────────────────────────────────────────────────────────
    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    draw_quads(mask_bgr)
    put_text(mask_bgr, "VIEW: MASK  — white = blue felt detected",   (10, 22))
    put_text(mask_bgr, "Blue = table quad   Yellow = carpet quad",   (10, 44))

    # ── EDGES (clean overlay) ──────────────────────────────────────────────────
    edges = image.copy()
    if carpet_quad is not None:
        # fill carpet region semi-transparently
        overlay = edges.copy()
        cv2.fillPoly(overlay, [carpet_quad], (180, 120, 40))
        cv2.addWeighted(overlay, 0.25, edges, 0.75, 0, edges)
    if table_quad is not None:
        overlay2 = edges.copy()
        cv2.fillPoly(overlay2, [table_quad], (40, 40, 200))
        cv2.addWeighted(overlay2, 0.15, edges, 0.85, 0, edges)
    draw_quads(edges)
    put_text(edges, "VIEW: EDGES  — carpet fill=brown  table fill=blue",  (10, 22))
    put_text(edges, "Blue outline = detected table   Yellow = carpet",     (10, 44))

    # ── SCAN DEBUG ─────────────────────────────────────────────────────────────
    scan_dbg = image.copy()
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
    legend = [
        "VIEW: SCAN DEBUG  — coloured rays per edge",
        "dot = sample pt   green circle = transition hit",
        "Blue = final table quad   Yellow = carpet quad",
    ]
    for i, ln in enumerate(legend):
        put_text(scan_dbg, ln, (10, 22 + i * 22))

    return result, mask_bgr, edges, scan_dbg


# ══════════════════════════════════════════════════════════════════════════════
# Main loop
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


def main():
    image_paths = collect_images(sys.argv[1:])
    if not image_paths:
        print("No images found. Pass a folder or filenames as arguments.")
        sys.exit(1)

    print(f"Found {len(image_paths)} image(s).")
    print("Controls: V=cycle view  N/P=next/prev  +/-=border  [/]=scan  S=save  Q=quit")

    img_idx          = 0
    view_idx         = 0
    border_expand_px = DEFAULT_BORDER_EXPAND_PX
    max_scan_px      = DEFAULT_MAX_SCAN_PX
    views            = None
    needs_rebuild    = True

    cv2.namedWindow("detect_table_tester", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("detect_table_tester", 1280, 720)

    while True:
        if needs_rebuild:
            path  = image_paths[img_idx]
            image = cv2.imread(path)
            if image is None:
                print(f"Could not read: {path}")
                img_idx = (img_idx + 1) % len(image_paths)
                continue

            print(f"[{img_idx+1}/{len(image_paths)}] {os.path.basename(path)}  "
                  f"border={border_expand_px}  scan={max_scan_px}")

            views         = build_views(image, border_expand_px, max_scan_px)
            needs_rebuild = False

        display = views[view_idx]
        title   = (f"[{img_idx+1}/{len(image_paths)}] {os.path.basename(image_paths[img_idx])} "
                   f"— {VIEW_NAMES[view_idx]}")
        cv2.setWindowTitle("detect_table_tester", title)
        cv2.imshow("detect_table_tester", display)

        key = cv2.waitKey(30) & 0xFF

        if key in (ord('q'), 27):           # Q / Esc — quit
            break
        elif key == ord('v'):               # cycle view
            view_idx = (view_idx + 1) % len(VIEW_NAMES)
        elif key in (ord('n'), 83):         # next image  (83 = →)
            img_idx       = (img_idx + 1) % len(image_paths)
            needs_rebuild = True
        elif key in (ord('p'), 81):         # prev image  (81 = ←)
            img_idx       = (img_idx - 1) % len(image_paths)
            needs_rebuild = True
        elif key in (ord('+'), ord('=')):   # increase border
            border_expand_px += 5
            needs_rebuild = True
        elif key == ord('-'):               # decrease border
            border_expand_px = max(0, border_expand_px - 5)
            needs_rebuild = True
        elif key == ord(']'):               # increase scan range
            max_scan_px  += 5
            needs_rebuild = True
        elif key == ord('['):               # decrease scan range
            max_scan_px   = max(5, max_scan_px - 5)
            needs_rebuild = True
        elif key == ord('s'):               # save
            fname = (f"save_{os.path.splitext(os.path.basename(image_paths[img_idx]))[0]}"
                     f"_{VIEW_NAMES[view_idx].replace(' ','_')}.png")
            cv2.imwrite(fname, views[view_idx])
            print(f"Saved: {fname}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()