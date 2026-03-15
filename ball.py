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

def detect_balls(image, table_quad, debug_dir, name, ext):
    name = name[:name.rfind('.')]
    debug_image = image.copy()
    h, w = image.shape[:2]

    # --- Step 1: Table mask ---
    table_mask = np.zeros((h, w), dtype=np.uint8)
    pts = table_quad.reshape(-1, 2).astype(np.int32)
    cv2.fillPoly(table_mask, [pts], 255)

    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    table_mask_inner = cv2.erode(table_mask, erode_kernel)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # --- Step 2: Adaptive felt color sampling ---
    M = cv2.moments(pts.reshape(-1, 1, 2))
    cx_table = int(M["m10"] / M["m00"])
    cy_table = int(M["m01"] / M["m00"])
    patch    = hsv[cy_table-15:cy_table+15, cx_table-15:cx_table+15]
    felt_h   = float(np.median(patch[:,:,0]))
    felt_s   = float(np.median(patch[:,:,1]))
    felt_v   = float(np.median(patch[:,:,2]))

    lower_felt = np.array([max(0,   felt_h - 8),
                           max(0,   felt_s - 40),
                           max(0,   felt_v - 50)])
    upper_felt = np.array([min(180, felt_h + 8), 255, 255])

    blue_mask = cv2.inRange(hsv, lower_felt, upper_felt)
    non_blue  = cv2.bitwise_not(blue_mask)
    ball_mask = cv2.bitwise_and(non_blue, non_blue, mask=table_mask_inner)

    lower_dark = np.array([0,   0,  0])
    upper_dark = np.array([180, 60, 25])
    dark_mask  = cv2.inRange(hsv, lower_dark, upper_dark)
    ball_mask  = cv2.bitwise_and(ball_mask, cv2.bitwise_not(dark_mask))

    # --- Step 3: Clean up ---
    kernel    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ball_mask = cv2.morphologyEx(ball_mask, cv2.MORPH_OPEN,  kernel)
    ball_mask = cv2.morphologyEx(ball_mask, cv2.MORPH_CLOSE, kernel)

    # --- Step 4: Contours with perspective-aware size filter ---
    contours, _ = cv2.findContours(ball_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    balls = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 50:   # absolute minimum to ignore single pixel noise
            continue

        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue

        circularity = (4 * np.pi * area) / (perimeter ** 2)
        if circularity < 0.35:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect_ratio = bw / bh
        if aspect_ratio > 4.0 or aspect_ratio < 0.25:
            continue

        cx, cy = x + bw // 2, y + bh // 2

        # --- Perspective-aware size filter ---
        expected_area, expected_diam = get_expected_ball_area(cx, cy, table_quad)

        # Allow 40% smaller and 100% larger than expected
        # (looser upper bound handles balls close to camera or clustered)
        area_min = expected_area * 0.4
        area_max = expected_area * 2.5

        print(f"  pos=({cx},{cy}) area={area:.0f} "
              f"expected={expected_area:.0f} "
              f"range=[{area_min:.0f}-{area_max:.0f}] "
              f"circ={circularity:.2f} ar={aspect_ratio:.2f} → "
              f"{'✅' if area_min <= area <= area_max else '❌'}")

        if not (area_min <= area <= area_max):
            continue

        balls.append({
            "x": int(x), "y": int(y),
            "w": int(bw), "h": int(bh),
            "cx": int(cx), "cy": int(cy)
        })

        # Draw box + expected diameter circle for visual debugging
        cv2.rectangle(debug_image, (x, y), (x+bw, y+bh), (0, 255, 0), 2)
        cv2.circle(debug_image, (cx, cy), int(expected_diam / 2), (255, 255, 0), 1)
        cv2.putText(debug_image, f"{len(balls)}", (x, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    cv2.polylines(debug_image, [pts], True, (255, 0, 0), 2)
    cv2.imwrite(os.path.join(debug_dir, f"{name[:name.rfind('.')]}_ball_mask.png"),   ball_mask)
    #cv2.imwrite(os.path.join(debug_dir, f"{name}_balls_debug{ext}"), debug_image)

    print(f"[{name}] Detected {len(balls)} balls")
    return balls
