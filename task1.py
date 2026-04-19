import json
import cv2
import os
import numpy as np
from table import warp_table
from ball import *
from table_detect import detect_table
from table import detect_table as detect_table_org
from split_images_by_view import classify_image_view

BALL_CATEGORIES = {"Solid", "Striped", "Black", "Cue"}
FELT_H_MARGIN  = 15
FELT_S_MARGIN  = 66
FELT_V_MARGIN  = 97
DARK_S_MAX     = 41
DARK_V_MAX     = 57
ERODE_TABLE    = 3
MORPH_KERNEL   = 3
AREA_MIN       = 271
AREA_MAX       = 9724
CIRCULARITY_MIN= 24
ASPECT_MIN     = 47
ASPECT_MAX     = 201

BASE_TABLE_PARAMS = dict(
    border_expand=30,
    min_scan_scale=15,
    max_scan_scale=150,
    n_samples=40,
    inlier_thresh=2,
    min_offset=8,
    canny_low=30,
    canny_high=100,
    method=0,
)

TABLE_PARAMS_BY_VIEW = {
    "front": BASE_TABLE_PARAMS,
    # Nas vistas laterais a mesa esta mais deformada pela perspetiva; usamos
    # mais raios e uma janela maior para encontrar a borda exterior.
    "side": {
        **BASE_TABLE_PARAMS,
        "border_expand": 42,
        "min_scan_scale": 8,
        "max_scan_scale": 220,
        "n_samples": 80,
        "inlier_thresh": 4,
    },
    # Nas top-down o felt e quase retangular; a borda exterior esta mais perto,
    # por isso uma expansao menor evita apanhar fundo/overlays.
    "top_down": {
        **BASE_TABLE_PARAMS,
        "border_expand": 24,
        "min_scan_scale": 5,
        "max_scan_scale": 120,
        "n_samples": 70,
        "inlier_thresh": 2,
    },
}


def table_params_for_view(view):
    params = TABLE_PARAMS_BY_VIEW.get(view, BASE_TABLE_PARAMS).copy()
    params["view"] = view
    return params

def load_input(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)
    return data["image_path"]

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def draw_table(image, table_quad):
    debug = image.copy()

    if table_quad is not None:
        # Desenhar o contorno da mesa
        cv2.drawContours(debug, [table_quad], -1, (0, 255, 0), 3)

        # Transformar o array no formato Nx2
        pts = table_quad.reshape(-1, 2)

        # Desenhar cada ponto e respetivo índice
        for i, (x, y) in enumerate(pts):
            cv2.circle(debug, (int(x), int(y)), 6, (0, 0, 255), -1)
            cv2.putText(debug, str(i), (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return debug

def process_image(image_path, debug_dir,
                  # ↓ paste values from tuned_params.json here
                  felt_h_margin ,
                  felt_s_margin,
                  felt_v_margin,
                  dark_s_max,
                  dark_v_max,
                  erode_table ,
                  morph_kernel,
                  area_min,
                  area_max,
                  circularity_min,
                  aspect_min,
                  aspect_max,
                  table_params=None):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Erro a carregar imagem: {image_path}")

    # Usa parametros especificos para a vista da imagem. Isto ajuda porque
    # front, side e top_down precisam de scans/expansoes diferentes.
    if table_params is None:
        table_view = classify_image_view(image)
        params = table_params_for_view(table_view)
    else:
        params = table_params.copy()
        table_view = params.get("view", "custom")


    table_quad, carpet_quad, mask, _, _, _ = detect_table(image.copy(), params)
    if table_quad is None or len(table_quad) != 4:
        fallback_table_quad, fallback_carpet_quad, fallback_mask = detect_table_org(image.copy())
        if fallback_table_quad is not None and len(fallback_table_quad) == 4:
            table_quad = fallback_table_quad
            carpet_quad = fallback_carpet_quad
            mask = fallback_mask

    if mask is None:
        mask = np.zeros(image.shape[:2], dtype=np.uint8)

    base_name = os.path.basename(image_path)
    name, ext = os.path.splitext(base_name)

    debug_path  = os.path.join(debug_dir, f"{name[:name.rfind('.')]}_table_debug{ext}")
    mask_path   = os.path.join(debug_dir, f"{name[:name.rfind('.')]}_mask.png")
    warped_path = os.path.join(debug_dir, f"{name[:name.rfind('.')]}_warped{ext}")
    warped_path2 = os.path.join(debug_dir, f"{name[:name.rfind('.')]}_warped2{ext}")

    if table_quad is not None and len(table_quad) == 4:
        ball_quad = carpet_quad if carpet_quad is not None and len(carpet_quad) == 4 else table_quad
        debug_image  = draw_table(image, table_quad)
        warped_table = warp_table(image, table_quad)
        clean_w_t, clean_mask = clean_warped_table_edges(warped_table, 50)
        balls = detect_balls(
            image, ball_quad, debug_dir, name, ext,
            # ↓ paste values from tuned_params.json here
            felt_h_margin  = felt_h_margin,
            felt_s_margin  = felt_s_margin,
            felt_v_margin  = felt_v_margin,
            dark_s_max     = dark_s_max,
            dark_v_max     = dark_v_max,
            erode_table    = erode_table,
            morph_kernel   = morph_kernel,
            area_min       = area_min,
            area_max       = area_max,
            circularity_min= circularity_min,
            aspect_min     = aspect_min,
            aspect_max     = aspect_max,
        )
    else:
        print(f"[{name}] Mesa não detetada com confiança.")
        debug_image  = image.copy()
        warped_table = np.zeros((500, 1000, 3), dtype=np.uint8)
        clean_w_t    = warped_table.copy()
        balls        = []

    #cv2.imwrite(debug_path, debug_image)
    #cv2.imwrite(mask_path, mask)
    #cv2.imwrite(warped_path, warped_table)
    #cv2.imwrite(warped_path2, clean_w_t)

    return {
        "image_path": image_path,
        "num_balls":  len(balls),
        "balls":      balls
    }

def clean_warped_table_edges(warped_img, rail_width_px=40):
    """
    Refines the boundary of an already warped pool table image to include
    the gray rails and pocket edges, blacking out external noise.

    Arguments:
        warped_img: The BGR image of the warped pool table.
        rail_width_px: Estimated width of the gray rail in pixels in the warped image.
                       Increase this if rails are still cut off.
                       Decrease if distorted text artifacts on left are included.

    Returns:
        A cleaned image with the background set to dark neutral gray.
        A debug image visualization of the search steps.
    """
    h, w = warped_img.shape[:2]
    debug_viz = warped_img.copy()
    
    # --- STEP 1: Segment Blue Cloth ---
    hsv = cv2.cvtColor(warped_img, cv2.COLOR_BGR2HSV)
    # Refined HSV bounds for typical pool table blue (adjust if needed)
    lower_blue = np.array([90, 80, 20])  
    upper_blue = np.array([130, 255, 255])
    cloth_mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # Clean mask: Use morphological operations to bridge gaps from balls/cues
    # and create a solid shape
    kernel_clean = np.ones((15, 15), np.uint8)
    cloth_mask = cv2.morphologyEx(cloth_mask, cv2.MORPH_CLOSE, kernel_clean)
    cloth_mask = cv2.morphologyEx(cloth_mask, cv2.MORPH_OPEN, kernel_clean)

    # Find the main cloth region
    contours, _ = cv2.findContours(cloth_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        # Fallback if cloth detection fails - return original image
        return warped_img, None
    main_cloth_contour = max(contours, key=cv2.contourArea)
    
    # --- STEP 2: Define Maximum Outer Search Boundary ---
    # Draw filled cloth shape on a blank canvas to create 'Search Zone A' (the inner limit)
    inner_limit_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(inner_limit_mask, [main_cloth_contour], -1, 255, -1)
    
    # Expand that mask to create 'Search Zone B' (the estimated outer limit)
    # It must cover all gray rails but hopefully not background text artifacts
    # on the extreme left.
    kernel_dilate = np.ones((rail_width_px, rail_width_px), np.uint8)
    outer_limit_mask = cv2.dilate(inner_limit_mask, kernel_dilate, iterations=1)
    
    # We are searching specifically *for gray rails* in the space between the cloth and the void
    true_search_zone_mask = cv2.bitwise_not(inner_limit_mask)
    true_search_zone_mask = cv2.bitwise_and(true_search_zone_mask, outer_limit_mask)

    # Debug visualization: Zone in Magenta
    debug_overlay_zone = warped_img.copy()
    debug_overlay_zone[true_search_zone_mask == 255] = [255, 0, 255] # Search area magenta

    # --- STEP 3: Outside-In Canny Edge Detection within Zone ---
    # Perform standard edge detection
    gray_img = cv2.cvtColor(warped_img, cv2.COLOR_BGR2GRAY)
    # Blur to reduce noise from diamonds
    blurred_gray = cv2.GaussianBlur(gray_img, (5, 5), 0)
    
    # Canny parameters adjusted for lower contrast dark transitions of the rails
    # Low threshold is low, high threshold moderate.
    edges_full = cv2.Canny(blurred_gray, 30, 100)
    
    # RESTRICT EDGES: Limit detected edges to only those *within* the gray rail search zone
    relevant_edges_mask = cv2.bitwise_and(edges_full, true_search_zone_mask)
    
    # Clean relevant edges: connect small segments
    relevant_edges_mask = cv2.dilate(relevant_edges_mask, np.ones((3,3), np.uint8), iterations=1)

    # Debug visualization: considered edges in bright green
    debug_overlay_edges = warped_img.copy()
    debug_overlay_edges[relevant_edges_mask == 255] = [0, 255, 0] # Edges green

    # --- STEP 4: Lock onto the *Outermost* Perimeter (Convex Hull) ---
    # Gather all the clean outer edges we found
    contours_edges, _ = cv2.findContours(relevant_edges_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours_edges:
        # Fallback - use approximate quad of cloth if outer edges not found
        peri = cv2.arcLength(main_cloth_contour, True)
        approx_quad = cv2.approxPolyDP(main_cloth_contour, 0.02 * peri, True)
        # Dilate points outward by rail width logic...
        # Simpler: use the dilated mask.
        final_boundary = np.argwhere(outer_limit_mask == 255).astype(np.float32)[:, [1, 0]]
        final_hull = cv2.convexHull(final_boundary).astype(np.int32)
    else:
        # Concatenate all edge points from separate contours to find their collective hull
        all_edge_points = np.concatenate(contours_edges)
        
        # Convex Hull mathematically guarantees the outermost possible boundary line
        # It will smoothly jump over pocket openings because pocket canny lines
        # are facing inwards, not outwards.
        final_hull = cv2.convexHull(all_edge_points)

    # Final Boundary Visualization
    final_boundary_viz = warped_img.copy()
    cv2.drawContours(final_boundary_viz, [final_hull], -1, (0, 0, 255), 3) # Boundary red

    # --- FINAL: Masking and Neutral Background ---
    # Create the final single-pixel table mask
    table_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(table_mask, [final_hull], -1, 255, -1) # Fill boundary
    
    # Apply final masking to clear artifacts
    cleaned_table = cv2.bitwise_and(warped_img, warped_img, mask=table_mask)
    
    # Set background to solid dark neutral gray (30,30,30)
    cleaned_table[table_mask == 0] = [30, 30, 30]

    # Combine debug steps for output
    # Organize debug viz into a 2x2 grid
    top_row = np.hstack((warped_img, debug_overlay_zone))
    bottom_row = np.hstack((debug_overlay_edges, final_boundary_viz))
    # Note: These debug steps are same size, make sure to add text labeling in real use
    full_debug_viz = np.vstack((top_row, bottom_row))
    # Full visualization is very large, let's just make it structured properly.
    
    # Structured debug display:
    # Top-Left: Original Warped Input
    # Top-Right: Isolated Search Zone for Rails (Magenta)
    # Bottom-Left: Candidate Outer Edges within Zone (Green)
    # Bottom-Right: Final Perimeter (Red Hull boundary)
    
    # Recreate debug structured proper with labeling
    warped_labeled = warped_img.copy()
    cv2.putText(warped_labeled, "INPUT (Warped)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    zone_labeled = debug_overlay_zone.copy()
    cv2.putText(zone_labeled, "1. RAIL SEARCH ZONE (Magenta)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    edges_labeled = debug_overlay_edges.copy()
    cv2.putText(edges_labeled, "2. RELEVANT EDGES (Green)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    hull_labeled = final_boundary_viz.copy()
    cv2.putText(hull_labeled, "3. FINAL PERIMETER (Red)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    structured_debug = np.vstack((np.hstack((warped_labeled, zone_labeled)), np.hstack((edges_labeled, hull_labeled))))
    # Shrink for display/output here (adjust logic depending on needs)
    # Example visualization (not saving here, but code provides)

    return cleaned_table, structured_debug

def main():
    input_json = "example_json/input.json"
    output_json = "output/output.json"
    debug_dir = "output/debug"

    ensure_dir("output")
    ensure_dir(debug_dir)

    # Ler lista de imagens (se não encontrar o JSON, avisa e sai)
    try:
        image_paths = load_input(input_json)
    except FileNotFoundError:
        print(f"Atenção: O ficheiro {input_json} não foi encontrado.")
        return

    results = []

    # Processar cada imagem individualmente
    for path in image_paths:
        print("Processing:", path)

        try:
            res = process_image(path, debug_dir,                        
                           felt_h_margin  = FELT_H_MARGIN,
                           felt_s_margin  = FELT_S_MARGIN,
                           felt_v_margin  = FELT_V_MARGIN,
                           dark_s_max     = DARK_S_MAX,
                           dark_v_max     = DARK_V_MAX,
                           erode_table    = ERODE_TABLE,
                           morph_kernel   = MORPH_KERNEL,
                           area_min       = AREA_MIN,
                           area_max       = AREA_MAX,
                           circularity_min= CIRCULARITY_MIN,
                           aspect_min     = ASPECT_MIN,
                           aspect_max     = ASPECT_MAX)
            results.append(res)

        except Exception as e:
            print("Erro:", e)

            # Mesmo em caso de erro, manter a estrutura do output
            results.append({
                "image_path": path,
                "num_balls": 0,
                "balls": []
            })

    # Guardar resultados finais em JSON
    with open(output_json, "w") as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    main()
