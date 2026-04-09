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
    """
    Given a point (cx, cy) inside the table, estimate the expected
    ball area based on its perspective distance from the camera.
    
    The table quad gives us:
    - Top edge (far from camera) → small balls
    - Bottom edge (close to camera) → large balls
    
    We interpolate linearly between them based on vertical position.
    """
    pts = table_quad.reshape(-1, 2).astype(np.float32)

    # Find top and bottom edges of the table
    # Top edge = two points with smallest y values
    sorted_by_y = pts[np.argsort(pts[:, 1])]
    top_pts    = sorted_by_y[:2]  # smallest y = top of image = far from camera
    bottom_pts = sorted_by_y[2:]  # largest y = bottom of image = close to camera

    top_y    = np.mean(top_pts[:, 1])
    bottom_y = np.mean(bottom_pts[:, 1])

    top_width    = np.linalg.norm(top_pts[1]    - top_pts[0])
    bottom_width = np.linalg.norm(bottom_pts[1] - bottom_pts[0])

    # How far is this point between top and bottom? 0.0 = top, 1.0 = bottom
    t = np.clip((cy - top_y) / (bottom_y - top_y), 0.0, 1.0)

    # Interpolate expected table width at this y position
    expected_width = top_width + t * (bottom_width - top_width)

    # Ball diameter is ~1/18 of table width at that depth
    expected_diameter = expected_width / 18.0
    expected_area     = np.pi * (expected_diameter / 2) ** 2

    return expected_area, expected_diameter

def detect_dark_balls(image, table_mask, hsv, pts):
    """
    Separate pass specifically for the black ball (and very dark balls).
    Looks for dark circular blobs inside the table that were
    removed by the dark mask in the main pass.
    """
    # Isolate dark regions inside table only
    lower_dark = np.array([0,   0,  0])
    upper_dark = np.array([180, 255, 60])  # V<60 = dark
    dark_blob_mask = cv2.inRange(hsv, lower_dark, upper_dark)
    dark_blob_mask = cv2.bitwise_and(dark_blob_mask, dark_blob_mask, mask=table_mask)

    # Remove the table rails (very thin dark border) using erosion
    # Rails are at the edges of the table mask — erode to remove them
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
def estimate_merge_count(area_ratio, size_ratio):
    if area_ratio >= 3.30 or size_ratio >= 2.90:
        return 4
    if area_ratio >= 2.45 or size_ratio >= 2.20:
        return 3
    return 2


def extract_split_seeds(roi_mask, expected_diameter, target_count, allow_geometric_fallback=False):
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
    pts = table_quad.reshape(-1, 2).astype(np.float32)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]
    start = int(np.argmin(pts[:, 0] + pts[:, 1]))
    return np.roll(pts, -start, axis=0)


def estimate_pocket_centers(table_quad):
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
    """
    Returns:
      accepted  — list of (x,y,w,h,cx,cy)
      rejected  — list of (x,y,w,h, reason_string)

    cp keys:
      min_abs_area    — absolute minimum contour area
      area_max        — absolute maximum contour area
      circularity_min — minimum circularity x100 (35 = 0.35)
      aspect_min      — minimum aspect ratio x100
      aspect_max      — maximum aspect ratio x100
    """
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

        # Rail and pocket artifacts tend to hug the table border. Use the
        # perspective-estimated ball diameter to reject blobs that sit too
        # close to the cushion to be a valid centered ball.
        _, expected_diameter = get_expected_ball_area(bcx, bcy, table_quad)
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

        # Absolute area range
        if area < cp["min_abs_area"]:
            rejected.append((x, y, bw, bh, "tiny"))
            continue
        if area > cp["area_max"]:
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

        expected_area, _ = get_expected_ball_area(bcx, bcy, table_quad)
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
