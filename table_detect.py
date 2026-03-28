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
    min_scan_scale = 45,   # × 0.01 → 0.30
    max_scan_scale = 126,  # × 0.01 → 1.80
    n_samples      = 200,
    inlier_thresh  = 2,
    min_offset     = 8,
    canny_low  = 30,
    canny_high = 100,
    method     = 0,
)

WINDOW      = "detect_table_tester"
CTRL_WINDOW = "controls"

def detect_table_edges_canny(image, approx_carpet,
                              border_px_per_edge=None,
                              min_scan_scale=0.3,
                              max_scan_scale=1.8,
                              canny_low=30,
                              canny_high=100,
                              n_samples=20,
                              inlier_thresh_px=4):
    """
    Alternative to the ray-scan method.
    For each carpet edge:
      1. Build a mask that covers only the outward strip (min_scan → max_scan pixels wide)
      2. Run Canny inside that strip
      3. Collect edge pixels, RANSAC-fit a line through them
      4. Intersect the 4 lines for the final quad
    """
    print("Running canny")
    gray         = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred      = cv2.GaussianBlur(gray, (5, 5), 0)
    h_img, w_img = image.shape[:2]
    pts          = approx_carpet.reshape(-1, 2).astype(np.float64)
    n            = len(pts)
    centroid     = pts.mean(axis=0)

    if border_px_per_edge is None:
        border_px_per_edge = estimate_border_px_per_edge(approx_carpet)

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

    def line_intersect(p1, d1, p2, d2):
        cross = d1[0]*d2[1] - d1[1]*d2[0]
        if abs(cross) < 1e-10:
            return None
        diff = p2 - p1
        t    = (diff[0]*d2[1] - diff[1]*d2[0]) / cross
        return p1 + t * d1

    fitted_lines = []
    debug_strips = []   # for visualisation: (strip_mask, edge_pts) per edge

    for i in range(n):
        p1         = pts[i]
        p2         = pts[(i + 1) % n]
        normal     = outward_normal(p1, p2)
        edge_dir   = (p2 - p1) / np.linalg.norm(p2 - p1)
        carpet_mid = (p1 + p2) / 2

        border_est = border_px_per_edge[i]
        min_d = max(2,  int(border_est * min_scan_scale))
        max_d = max(min_d + 5, int(border_est * max_scan_scale))

        # ── Build a strip mask for this edge ──────────────────────────────────
        # The strip covers pixels between min_d and max_d outward from the edge.
        # We do this by creating two filled polygons (outer and inner offset of
        # the edge) and subtracting.
        strip_mask = np.zeros((h_img, w_img), dtype=np.uint8)

        # Outer polygon: offset each vertex of THIS edge by max_d outward
        outer = np.array([
            p1 + normal * max_d,
            p2 + normal * max_d,
            p2 + normal * min_d,
            p1 + normal * min_d,
        ], dtype=np.int32)
        cv2.fillPoly(strip_mask, [outer], 255)

        # ── Run Canny inside the strip only ───────────────────────────────────
        canny_full = cv2.Canny(blurred, canny_low, canny_high)
        canny_strip = cv2.bitwise_and(canny_full, canny_full, mask=strip_mask)

        # Collect edge pixel coordinates
        edge_ys, edge_xs = np.where(canny_strip > 0)
        debug_strips.append((strip_mask, canny_strip))

        if len(edge_xs) < 5:
            # No edge found — fall back to carpet edge + min_d
            fallback = carpet_mid + normal * min_d
            fitted_lines.append((fallback, edge_dir))
            continue

        edge_pts = np.column_stack([edge_xs, edge_ys]).astype(np.float64)

        # ── RANSAC on the edge pixels ─────────────────────────────────────────
        # Project each edge pixel onto the normal axis to get its offset
        offsets = np.array([np.dot(p - carpet_mid, normal) for p in edge_pts])

        best_offset  = None
        best_inliers = 0

        # Only consider pixels within our expected range
        valid = (offsets >= min_d) & (offsets <= max_d)
        valid_offsets = offsets[valid]

        if len(valid_offsets) < 3:
            fallback = carpet_mid + normal * min_d
            fitted_lines.append((fallback, edge_dir))
            continue

        for _ in range(200):
            candidate = float(np.random.choice(valid_offsets))
            inliers   = int(np.sum(np.abs(offsets - candidate) <= inlier_thresh_px))
            if inliers > best_inliers:
                best_inliers = inliers
                best_offset  = candidate

        if best_offset is not None:
            # Refine with mean of inliers
            inlier_mask = np.abs(offsets - best_offset) <= inlier_thresh_px
            best_offset = float(np.mean(offsets[inlier_mask]))

        if best_offset is None or best_offset < min_d:
            best_offset = float(min_d)

        new_anchor = carpet_mid + normal * best_offset
        fitted_lines.append((new_anchor, edge_dir))

    # Intersect adjacent lines to get corners
    new_pts = []
    for i in range(4):
        p1, d1 = fitted_lines[i]
        p2, d2 = fitted_lines[(i + 1) % 4]
        pt = line_intersect(p1, d1, p2, d2)
        if pt is None:
            return None, debug_strips
        new_pts.append(pt)

    return np.array(new_pts, dtype=np.int32).reshape(-1, 1, 2), debug_strips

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

# ── Physical table constants (standard 9-ft pool table) ───────────────────────
# All measurements in mm. Adjust if you're shooting a different table size.
TABLE_REAL = {
    "long":  {"carpet": 2540, "total": 2946},   # playing surface / outer frame
    "short": {"carpet": 1270, "total": 1676},
}
# border ratio = (total - carpet) / (2 * total)  →  fraction of total that is ONE border
BORDER_RATIO_LONG  = (TABLE_REAL["long"]["total"]  - TABLE_REAL["long"]["carpet"])  / (2 * TABLE_REAL["long"]["total"])
BORDER_RATIO_SHORT = (TABLE_REAL["short"]["total"] - TABLE_REAL["short"]["carpet"]) / (2 * TABLE_REAL["short"]["total"])
# ≈ 0.139 and ≈ 0.245 respectively

def estimate_border_px_per_edge(approx_carpet):
    """
    Estimates the expected border thickness per edge, corrected for perspective.

    Key insight: opposite edges of the carpet are the SAME physical length,
    but the far edge appears shorter in pixels due to foreshortening.
    The border is also the same physical width on all sides, so the far edge's
    border_px must be scaled down by the same foreshortening factor.

    Steps:
    1. Pair up opposite edges (0-2 and 1-3)
    2. For each pair, the LONGER one is nearer the camera (less foreshortened)
    3. Classify pairs as long-side / short-side of the table
    4. Compute border_px for the near edge using the physical ratio
    5. Scale the far edge's border_px by (far_len / near_len)
    """
    pts = approx_carpet.reshape(-1, 2).astype(np.float64)
    n   = len(pts)

    lengths = []
    for i in range(n):
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        lengths.append(np.linalg.norm(p2 - p1))

    # Pair opposite edges: (0,2) and (1,3)
    # Edge i goes from vertex i to vertex (i+1)%4
    pair_A = (0, 2)  # edges 0 and 2 are opposite
    pair_B = (1, 3)  # edges 1 and 3 are opposite

    def border_for_pair(idx_a, idx_b):
        len_a = lengths[idx_a]
        len_b = lengths[idx_b]

        # The longer edge is nearer (less foreshortened)
        if len_a >= len_b:
            near_idx, far_idx = idx_a, idx_b
            near_len, far_len = len_a, len_b
        else:
            near_idx, far_idx = idx_b, idx_a
            near_len, far_len = len_b, len_a

        # Foreshortening factor: how much smaller the far edge appears
        foreshorten = far_len / near_len if near_len > 0 else 1.0

        # Classify this pair as long or short side of the table
        # The pair whose near edge is longer is the long side
        return near_idx, far_idx, near_len, far_len, foreshorten

    near_A, far_A, nlen_A, flen_A, fs_A = border_for_pair(*pair_A)
    near_B, far_B, nlen_B, flen_B, fs_B = border_for_pair(*pair_B)

    # Which pair is the long side of the table?
    # The long side pair has the bigger near edge
    if nlen_A >= nlen_B:
        long_near,  long_far,  long_fs  = near_A, far_A,  fs_A
        short_near, short_far, short_fs = near_B, far_B,  fs_B
    else:
        long_near,  long_far,  long_fs  = near_B, far_B,  fs_B
        short_near, short_far, short_fs = near_A, far_A,  fs_A

    # Compute border_px for near edges using physical ratio
    # border_px = edge_len * (border_ratio / (1 - border_ratio))
    long_near_border  = lengths[long_near]  * (BORDER_RATIO_LONG  / (1.0 - BORDER_RATIO_LONG))
    short_near_border = lengths[short_near] * (BORDER_RATIO_SHORT / (1.0 - BORDER_RATIO_SHORT))

    # Far edges: same physical border, but foreshortened
    long_far_border  = long_near_border  * long_fs
    short_far_border = short_near_border * short_fs

    # Assemble result in original edge order
    result = [0.0] * 4
    result[long_near]  = long_near_border
    result[long_far]   = long_far_border
    result[short_near] = short_near_border
    result[short_far]  = short_far_border

    return result


def detect_table_edges(image, approx_carpet,
                        n_samples=20,
                        inlier_thresh_px=4,
                        min_scan_scale=0.3,   # min_scan = border_px * this
                        max_scan_scale=1.8,   # max_scan = border_px * this
                        # legacy overrides — set to None to use auto
                        min_scan_px=None,
                        max_scan_px=None):
    """
    Same as before, but min/max scan range is now computed per edge
    from the physical border ratio unless explicit overrides are passed.
    """
    hsv          = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h_img, w_img = image.shape[:2]
    pts          = approx_carpet.reshape(-1, 2).astype(np.float64)
    n            = len(pts)
    centroid     = pts.mean(axis=0)

    # Per-edge border estimate
    border_px_per_edge = estimate_border_px_per_edge(approx_carpet)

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

        # ── Per-edge scan range ────────────────────────────────────────────────
        border_est = border_px_per_edge[i]
        edge_min_scan = int(min_scan_px) if min_scan_px is not None \
                        else max(2, int(border_est * min_scan_scale))
        edge_max_scan = int(max_scan_px) if max_scan_px is not None \
                        else max(edge_min_scan + 5, int(border_est * max_scan_scale))

        transition_pts = []
        edge_rays      = []

        for j in range(n_samples):
            t      = j / max(n_samples - 1, 1)
            sample = p1 + t * (p2 - p1)
            hit    = None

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

        debug_rays.append(edge_rays)

        best_offset = fit_line_ransac(
            transition_pts, normal, carpet_mid,
            inlier_thresh_px = inlier_thresh_px,
            min_offset_px    = edge_min_scan,
            min_scan_px      = edge_min_scan,
        )

        if best_offset is None:
            fitted_lines.append(None)
        else:
            fitted_lines.append((carpet_mid + normal * best_offset, edge_dir))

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

    lower_blue = np.array([95, 140,  60])
    upper_blue = np.array([125, 255, 255])
    mask       = cv2.inRange(hsv, lower_blue, upper_blue)

    # ── Step 1: aggressive close to seal the border bleed ─────────────────────
    # Large kernel fills the gaps where bright scoreboard/banner pixels
    # bleed into the felt mask at the corners
    kernel_close = np.ones((15, 15), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

    # Standard open to remove noise outside the table
    kernel_open = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)

    # ── Step 2: flood-fill from image border to kill background blobs ─────────
    # Any white region touching the image border is background, not felt.
    # Flood-fill it to black before finding contours.
    h, w   = mask.shape[:2]
    flood  = mask.copy()
    # Create a border seed mask (1px frame around the image)
    border_mask = np.zeros((h + 2, w + 2), np.uint8)
    for x in range(w):
        if flood[0, x] == 255:
            cv2.floodFill(flood, border_mask, (x, 0), 0)
        if flood[h-1, x] == 255:
            cv2.floodFill(flood, border_mask, (x, h-1), 0)
    for y in range(h):
        if flood[y, 0] == 255:
            cv2.floodFill(flood, border_mask, (0, y), 0)
        if flood[y, w-1] == 255:
            cv2.floodFill(flood, border_mask, (w-1, y), 0)
    mask = flood

    # ── Step 3: another open pass after flood-fill to clean up stragglers ─────
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, mask, []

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

        # ── Sanity check: bounding rect should be roughly table-shaped ────────
        # A pool table is always wider than tall (or close to it).
        # If the bounding box is extremely tall and thin, it's a false positive
        # (e.g. a banner blob merged with a side blob).
        x_r, y_r, w_r, h_r = cv2.boundingRect(hull)
        aspect = w_r / max(h_r, 1)
        if aspect < 0.4 or aspect > 5.0:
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

    hull          = cv2.convexHull(best_contour)
    peri          = cv2.arcLength(hull, True)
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

    # ── Sanity check the carpet quad corners ──────────────────────────────────
    # If any corner is outside the image bounds by more than a small margin,
    # the quad is clearly wrong — fall back to minAreaRect
    margin = 50
    quad_pts = approx_carpet.reshape(-1, 2)
    if (np.any(quad_pts[:, 0] < -margin) or np.any(quad_pts[:, 0] > w + margin) or
        np.any(quad_pts[:, 1] < -margin) or np.any(quad_pts[:, 1] > h + margin)):
        rect          = cv2.minAreaRect(hull)
        box           = cv2.boxPoints(rect)
        approx_carpet = np.int32(box).reshape(-1, 1, 2)

    border_px = estimate_border_px_per_edge(approx_carpet)

    if params.get('method', 0) == 0:
        approx_expanded, debug_rays = detect_table_edges(
            image, approx_carpet,
            n_samples        = params['n_samples'],
            inlier_thresh_px = params['inlier_thresh'],
            min_scan_scale   = params['min_scan_scale'] / 100.0,
            max_scan_scale   = params['max_scan_scale'] / 100.0,
        )
    else:
        approx_expanded, debug_rays = detect_table_edges_canny(
            image, approx_carpet,
            border_px_per_edge = border_px,
            min_scan_scale     = params['min_scan_scale'] / 100.0,
            max_scan_scale     = params['max_scan_scale'] / 100.0,
            canny_low          = params['canny_low'],
            canny_high         = params['canny_high'],
            n_samples          = params['n_samples'],
            inlier_thresh_px   = params['inlier_thresh'],
        )
        
    approx_expanded, debug_rays = detect_table_edges(
        image, approx_carpet,
        n_samples        = params['n_samples'],
        inlier_thresh_px = params['inlier_thresh'],
        min_scan_scale   = params['min_scan_scale'] / 100.0,
        max_scan_scale   = params['max_scan_scale'] / 100.0,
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
    table_quad, carpet_quad, mask, debug_data = detect_table(image, params)
    method = params.get('method', 0)

    def draw_quads(img):
        if table_quad  is not None:
            cv2.polylines(img, [table_quad],  True, (255,   0,   0), 2)
        if carpet_quad is not None:
            cv2.polylines(img, [carpet_quad], True, (0,   255, 255), 2)

    status = (f"border={params['border_expand']}  "
            f"min_scan_scale={params['min_scan_scale']/100:.2f}  "
            f"max_scan_scale={params['max_scan_scale']/100:.2f}  "
            f"samples={params['n_samples']}  "
            f"inlier={params['inlier_thresh']}  "
            f"min_off={params['min_offset']}")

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
    scan_dbg = image.copy()

    edge_colors = [(0, 200, 255), (255, 100, 0), (0, 255, 100), (200, 0, 255)]
    for edge_idx, edge_rays in enumerate(debug_data):
        col = edge_colors[edge_idx % len(edge_colors)]
        for (sample, hit) in edge_rays:
            sx, sy = int(round(sample[0])), int(round(sample[1]))
            cv2.circle(scan_dbg, (sx, sy), 2, col, -1)
            if hit is not None:
                hx, hy = int(round(hit[0])), int(round(hit[1]))
                cv2.line(scan_dbg, (sx, sy), (hx, hy), col, 1)
                cv2.circle(scan_dbg, (hx, hy), 3, (0, 255, 0), -1)
    put_text(scan_dbg, "VIEW: SCAN DEBUG (Ray)  |  coloured rays  green=transition hit", (10, 22))

    draw_quads(scan_dbg)
    put_text(scan_dbg, status, (10, 44), scale=0.42, color=(200, 200, 200))
    put_text(scan_dbg, "VIEW: SCAN DEBUG  |  coloured rays per edge  green=transition hit", (10, 22))
    put_text(scan_dbg, status, (10, 44), scale=0.42, color=(200, 200, 200))

    return result, mask_bgr, edges, scan_dbg


# ══════════════════════════════════════════════════════════════════════════════
# Trackbar helpers
# ══════════════════════════════════════════════════════════════════════════════

def create_controls():
    cv2.namedWindow(CTRL_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CTRL_WINDOW, 500, 300)

    bars = [
        ("border_expand",  DEFAULTS['border_expand'],  150),
        ("min_scan_scale", DEFAULTS['min_scan_scale'], 100),
        ("max_scan_scale", DEFAULTS['max_scan_scale'], 300),
        ("n_samples",      DEFAULTS['n_samples'],      100),
        ("inlier_thresh",  DEFAULTS['inlier_thresh'],   30),
        ("min_offset",     DEFAULTS['min_offset'],     100),
        ("canny_low",      DEFAULTS['canny_low'],      300),
        ("canny_high",     DEFAULTS['canny_high'],     300),
        ("method",         DEFAULTS['method'],           1),  # 0=ray  1=canny
    ]
    for name, default, maxval in bars:
        cv2.createTrackbar(name, CTRL_WINDOW, default, maxval, lambda x: None)


def read_params():
    p = {name: cv2.getTrackbarPos(name, CTRL_WINDOW) for name in DEFAULTS}
    #p['min_scan_scale'] = max(1,  p['min_scan_scale'])
    #p['max_scan_scale'] = max(p['min_scan_scale'] + 10, p['max_scan_scale'])
    #p['n_samples']      = max(2,  p['n_samples'])
    #p['canny_high']     = max(p['canny_low'] + 1, p['canny_high'])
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