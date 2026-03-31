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

def get_edge_points_between(hull_pts, corner_a, corner_b, n_points=20):
    """
    From the convex hull point sequence, extract the actual hull points
    that lie between two corners, instead of just drawing a straight line.
    """
    pts = hull_pts.reshape(-1, 2)
    
    # Find indices of the two corners in the hull
    def nearest_idx(pt):
        dists = np.linalg.norm(pts - pt, axis=1)
        return np.argmin(dists)
    
    idx_a = nearest_idx(corner_a)
    idx_b = nearest_idx(corner_b)
    
    # Extract points going from a → b (wrapping around if needed)
    n = len(pts)
    if idx_a <= idx_b:
        segment = pts[idx_a:idx_b+1]
    else:
        segment = np.vstack([pts[idx_a:], pts[:idx_b+1]])
    
    return segment

from table import order_points
def build_full_quad_contour(approx_carpet, hull):
    """
    Rebuilds the table boundary using actual hull edges between corners,
    instead of straight lines. This captures bowing/curved felt edges.
    """
    corners = order_points(approx_carpet.reshape(-1, 2))  # [TL, TR, BR, BL]
    hull_pts = cv2.convexHull(hull, clockwise=False)
    
    # For each edge (TL→TR, TR→BR, BR→BL, BL→TL), get real hull points
    full_contour = []
    corner_pairs = [
        (corners[0], corners[1]),  # top edge
        (corners[1], corners[2]),  # right edge
        (corners[2], corners[3]),  # bottom edge
        (corners[3], corners[0]),  # left edge
    ]
    
    for ca, cb in corner_pairs:
        segment = get_edge_points_between(hull_pts, ca, cb)
        full_contour.append(segment)
    
    return np.vstack(full_contour).reshape(-1, 1, 2).astype(np.int32)

def find_table_contour(contours, image_shape):
    h, w = image_shape[:2]
    image_area = h * w
    candidates = []

    for c in contours:
        area = cv2.contourArea(c)
        
        # Table should be a significant portion of the image
        if area < image_area * 0.1 or area > image_area * 0.85:
            continue

        # Convexity check — table should be roughly convex
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            continue
        solidity = area / hull_area
        if solidity < 0.7:  # noisy/irregular contours will fail this
            continue

        # Should be roughly centered in the image
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
        if cx < w * 0.2 or cx > w * 0.8:  # centroid too far left/right
            continue

        candidates.append((area, c))

    if not candidates:
        return None

    # Largest passing candidate is the table
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]

def contour_to_quad(contour):
    # Get the convex hull and ONLY use these points for grouping and fitting.
    # This acts like a rubber band, completely ignoring the inward dips of the pockets.
    hull = cv2.convexHull(contour)
    hull_pts = hull.reshape(-1, 2).astype(np.float32)

    peri = cv2.arcLength(hull, True)
    approx = cv2.approxPolyDP(hull, 0.02 * peri, True)

    if len(approx) == 4:
        guide = approx.reshape(4, 2)
    else:
        rect = cv2.minAreaRect(hull)
        guide = cv2.boxPoints(rect)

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

    return np.int32(corners).reshape(-1, 1, 2)

def detect_table(image, params):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_blue = np.array([90, 130,  50])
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
    table_contour = find_table_contour(contours, image.shape)

    if table_contour is not None:
        quad = contour_to_quad(table_contour)
        quad_ordered = order_points(quad.reshape(-1, 2)).astype(np.int32)

    else:
        print("Countour not found for image")
        return None, None, None, None
    #border_px = estimate_border_px_per_edge(quad_ordered)


    approx_expanded, debug_rays = detect_table_edges(
        image, quad_ordered,
        n_samples        = params['n_samples'],
        inlier_thresh_px = params['inlier_thresh'],
        min_scan_scale   = params['min_scan_scale'] / 100.0,
        max_scan_scale   = params['max_scan_scale'] / 100.0,
    )
        
    if approx_expanded is None:
        approx_expanded = expand_polygon(quad_ordered, params['border_expand'])

    return approx_expanded, quad_ordered, mask, debug_rays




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