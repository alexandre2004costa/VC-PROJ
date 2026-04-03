import cv2
import numpy as np
import os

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
    accepted, rejected = filter_contours(ball_mask, table_quad, cp)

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
def filter_contours(ball_mask, table_quad, cp):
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
    contours, _ = cv2.findContours(ball_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    table_poly = table_quad.reshape(-1, 1, 2).astype(np.int32)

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

        ar = bw / bh if bh > 0 else 0
        if ar < ar_min or ar > ar_max:
            rejected.append((x, y, bw, bh, f"ar={ar:.2f}"))
            continue

        accepted.append((x, y, bw, bh, bcx, bcy))

    return accepted, rejected
