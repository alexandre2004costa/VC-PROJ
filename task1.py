import json
import cv2
import os
import numpy as np
from table import warp_table
from ball import *
from table_detect import detect_table
from table import detect_table as detect_table_org

FELT_H_MARGIN  = 8
FELT_S_MARGIN  = 40
FELT_V_MARGIN  = 50
DARK_S_MAX     = 60
DARK_V_MAX     = 25
ERODE_TABLE    = 15
MORPH_KERNEL   = 5
AREA_MIN       = 150
AREA_MAX       = 6000
CIRCULARITY_MIN= 40
ASPECT_MIN     = 25
ASPECT_MAX     = 400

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
                  aspect_max):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Erro a carregar imagem: {image_path}")

    params = dict(
        border_expand  = 30,
        min_scan_scale = 45,   # × 0.01 → 0.30
        max_scan_scale = 126,  # × 0.01 → 1.80
        n_samples      = 20,
        inlier_thresh  = 2,
        min_offset     = 8,
        canny_low  = 30,
        canny_high = 100,
        method     = 0,
    )
    table_quad, _, mask, _ = detect_table(image, params)
    #table_quad, _, mask = detect_table_org(image)

    base_name = os.path.basename(image_path)
    name, ext = os.path.splitext(base_name)

    debug_path  = os.path.join(debug_dir, f"{name[:name.rfind('.')]}_table_debug{ext}")
    mask_path   = os.path.join(debug_dir, f"{name[:name.rfind('.')]}_mask.png")
    warped_path = os.path.join(debug_dir, f"{name[:name.rfind('.')]}_warped{ext}")

    if table_quad is not None and len(table_quad) == 4:
        debug_image  = draw_table(image, table_quad)
        warped_table = warp_table(image, table_quad)
        balls = detect_balls(
            image, table_quad, debug_dir, name, ext,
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
        balls        = []

    cv2.imwrite(debug_path, debug_image)
    cv2.imwrite(mask_path, mask)
    cv2.imwrite(warped_path, warped_table)

    return {
        "image_path": image_path,
        "num_balls":  len(balls),
        "balls":      balls
    }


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