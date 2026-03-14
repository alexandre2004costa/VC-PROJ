import json
import cv2
import os
import numpy as np


def load_input(json_path):
    """
    Lê o ficheiro JSON de entrada e devolve a lista de caminhos das imagens.

    Parâmetros:
    - json_path: caminho para o ficheiro input.json

    Retorna:
    - lista de paths das imagens
    """
    with open(json_path, "r") as f:
        data = json.load(f)
    return data["image_path"]


def ensure_dir(path):
    """
    Garante que uma pasta existe.
    Se não existir, é criada automaticamente.

    Parâmetros:
    - path: caminho da pasta a criar/verificar
    """
    os.makedirs(path, exist_ok=True)


def detect_table(image):
    """
    Deteta a mesa de bilhar com base na cor azul.

    Estratégia:
    1. Converter a imagem para HSV
    2. Criar uma máscara com os píxeis azuis (limites apertados para ignorar fundo)
    3. Limpar ruído com operações morfológicas
    4. Encontrar os contornos
    5. Escolher o contorno mais provável da mesa com base em área + proximidade ao centro
    6. Envolver o contorno (Convex Hull) para ignorar buracos e tacos
    7. Aproximar esse contorno a um polígono de exatamente 4 pontos

    Parâmetros:
    - image: imagem original lida com OpenCV

    Retorna:
    - approx: polígono aproximado da mesa (4 pontos)
    - mask: máscara binária da segmentação azul
    """

    # Converter a imagem de BGR para HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Intervalo de azul que representa a mesa (limites apertados para focar apenas 
    # no azul vibrante do pano da mesa e ignorar as zonas escuras do fundo) 
    lower_blue = np.array([95, 140, 60])
    upper_blue = np.array([125, 255, 255])

    # Criar máscara binária:
    # branco onde a imagem está dentro do intervalo azul
    # preto no resto
    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # Kernel usado nas operações morfológicas
    kernel = np.ones((5, 5), np.uint8)

    # Fecho morfológico:
    # ajuda a fechar pequenos buracos dentro da região azul
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Abertura morfológica:
    # ajuda a remover pequenos ruídos isolados
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # Encontrar contornos externos da máscara
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Se não houver contornos, não foi possível detetar a mesa
    if not contours:
        return None, mask

    # Centro da imagem
    # A ideia é favorecer contornos perto do centro,
    # porque a mesa costuma estar aproximadamente centrada
    h, w = image.shape[:2]
    cx, cy = w // 2, h // 2

    best_contour = None
    best_score = -float('inf')

    # Percorrer todos os contornos para escolher o melhor candidato
    for c in contours:

        # Área do contorno
        area = cv2.contourArea(c)

        # Ignorar contornos muito pequenos
        if area < 8000: 
            continue

        # Envolver o contorno (Convex Hull): funciona como um elástico à volta da mesa, 
        # ignorando as reentrâncias causadas pelos buracos ou braço do jogador
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            continue
        
        solidity = float(area) / hull_area

        if solidity < 0.75:
            continue

        # Calcular momentos para obter o centro do contorno
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue

        x = int(M["m10"] / M["m00"])
        y = int(M["m01"] / M["m00"])

        # Distância do centro do contorno ao centro da imagem
        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

        # Score simples:
        # queremos contornos grandes e perto do centro
        score = area - (dist * 100)

        if score > best_score:
            best_score = score
            best_contour = c

    # Se nenhum contorno válido foi encontrado
    if best_contour is None:
        return None, mask

    # Envolver o contorno (Convex Hull): funciona como um elástico à volta da mesa, 
    # ignorando as reentrâncias causadas pelos buracos ou braço do jogador
    hull = cv2.convexHull(best_contour)

    # Aproximar o polígono forçando a procura por exatamente 4 pontos
    # Vamos aumentar o epsilon gradualmente até o polígono ter exatamente 4 vértices
    peri = cv2.arcLength(hull, True)
    approx = None
    
    for i in range(1, 100):
        epsilon = (i * 0.005) * peri
        approx_temp = cv2.approxPolyDP(hull, epsilon, True)
        
        # Se encontramos exatamente 4 pontos, paramos a procura
        if len(approx_temp) == 4:
            approx = approx_temp
            break
        # Se reduziu para menos de 4 pontos (ex: triângulo), quebramos para não estragar mais
        elif len(approx_temp) < 4:
            break

    # Se o ciclo acima falhar e não encontrar exatamente 4 pontos,
    # usamos o minAreaRect como fallback para garantir um quadrilátero (retângulo envolvente)
    if approx is None or len(approx) != 4:
        rect = cv2.minAreaRect(hull)
        box = cv2.boxPoints(rect)
        approx = np.int32(box).reshape(-1, 1, 2)

    return approx, mask


def order_points(pts):
    """
    Ordena os 4 pontos de um polígono de forma robusta, lidando com 
    ângulos de câmara laterais e perspetivas distorcidas.

    A ordem final garantida é sempre:
    [Canto Superior Esquerdo, Canto Superior Direito, Canto Inferior Direito, Canto Inferior Esquerdo]

    Parâmetros:
    - pts: array numpy com as coordenadas (x, y) dos 4 cantos detetados.

    Retorna:
    - rect: array numpy com os 4 pontos ordenados.
    """
    rect = np.zeros((4, 2), dtype="float32")
    
    # 1. Ordenar todos os pontos com base na coordenada X (da esquerda para a direita)
    xSorted = pts[np.argsort(pts[:, 0]), :]

    # 2. Separar os dois pontos mais à esquerda e os dois mais à direita
    leftMost = xSorted[:2, :]
    rightMost = xSorted[2:, :]

    # 3. Dos dois pontos da esquerda, o que tem menor Y (mais alto no ecrã) é o Topo-Esquerda
    leftMost = leftMost[np.argsort(leftMost[:, 1]), :]
    (tl, bl) = leftMost

    # 4. Dos dois pontos da direita, o que tem menor Y é o Topo-Direita
    rightMost = rightMost[np.argsort(rightMost[:, 1]), :]
    (tr, br) = rightMost

    # Atribuir à matriz final na ordem correta exigida pelo OpenCV
    rect[0] = tl
    rect[1] = tr
    rect[2] = br
    rect[3] = bl

    return rect
    

def warp_table(image, table_quad):
    """
    Aplica a Transformação de Perspetiva (Vista Top-Down) na imagem original,
    recortando e endireitando apenas a zona de jogo da mesa.

    Utiliza uma dimensão estática de 1000x500 píxeis para forçar a proporção real 
    de uma mesa de bilhar (2 para 1). 
    
    Parâmetros:
    - image: imagem original colorida.
    - table_quad: array numpy com os 4 cantos da mesa detetados.

    Retorna:
    - warped: imagem final recortada e transformada (1000x500 píxeis).
    """
    pts = table_quad.reshape(4, 2)
    rect = order_points(pts)

    # Em vez de calcular largura/altura com geometria do ecrã, forçamos a
    # perspetiva a assumir a dimensão real do objeto (2:1).
    maxWidth = 1000
    maxHeight = 500

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")

    # Esta função agora vai "desfazer" a câmara sabendo que a mesa original tem de medir 1000x500
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))

    return warped


def draw_table(image, table_quad):
    """
    Desenha o polígono detetado da mesa sobre a imagem original para debug visual.
    Assinala os 4 vértices e numera-os.

    Parâmetros:
    - image: imagem original colorida.
    - table_quad: array numpy com os 4 cantos da mesa detetados.

    Retorna:
    - debug: cópia da imagem original com a mesa desenhada.
    """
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

def estimate_ball_size_range(table_quad):
    """
    Balls closer to the camera (bottom of table) appear larger.
    Balls further away (top of table) appear smaller.
    Estimate min/max expected ball area from the table quad shape.
    """
    pts = table_quad.reshape(-1, 2).astype(np.float32)

    # Top edge (far from camera) — smaller balls
    top_width = np.linalg.norm(pts[1] - pts[0])
    # Bottom edge (close to camera) — larger balls  
    bot_width = np.linalg.norm(pts[2] - pts[3])

    # A ball is roughly 1/18th of the table width (standard pool table)
    ball_top = (top_width / 18)
    ball_bot = (bot_width / 18)

    # Convert diameter to area range with tolerance
    area_min = np.pi * (ball_top / 2 * 0.5) ** 2   # 50% smaller than expected
    area_max = np.pi * (ball_bot / 2 * 1.5) ** 2.5   # 50% larger than expected

    print(f"Expected ball diameter: {ball_top:.0f}px (far) to {ball_bot:.0f}px (near)")
    print(f"Area range: {area_min:.0f} to {area_max:.0f}")

    return area_min, area_max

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
    #cv2.imwrite(os.path.join(debug_dir, f"{name}_ball_mask.png"),   ball_mask)
    #cv2.imwrite(os.path.join(debug_dir, f"{name}_balls_debug{ext}"), debug_image)

    print(f"[{name}] Detected {len(balls)} balls")
    return balls


def process_image(image_path, debug_dir):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Erro a carregar imagem: {image_path}")

    table_quad, mask = detect_table(image)

    base_name = os.path.basename(image_path)
    name, ext = os.path.splitext(base_name)

    debug_path  = os.path.join(debug_dir, f"{name[:name.rfind('.')]}_table_debug{ext}")
    mask_path   = os.path.join(debug_dir, f"{name[:name.rfind('.')]}_mask.png")
    warped_path = os.path.join(debug_dir, f"{name[:name.rfind('.')]}_warped{ext}")

    if table_quad is not None and len(table_quad) == 4:
        debug_image  = draw_table(image, table_quad)
        warped_table = warp_table(image, table_quad)
        balls = detect_balls(image, table_quad, debug_dir, name, ext)
    else:
        print(f"[{name}] Mesa não detetada com confiança.")
        debug_image  = image.copy()
        warped_table = np.zeros((500, 1000, 3), dtype=np.uint8)
        balls        = []

    #cv2.imwrite(debug_path, debug_image)
    #cv2.imwrite(mask_path, mask)
    #cv2.imwrite(warped_path, warped_table)

    return {
        "image_path": image_path,
        "num_balls":  len(balls),
        "balls":      balls
    }


def main():
    """
    Função principal do programa.

    Responsável por:
    1. Definir paths de input e output
    2. Garantir que as pastas de output existem
    3. Ler a lista de imagens do JSON
    4. Processar cada imagem
    5. Guardar todos os resultados em output.json
    """

    input_json = "example_json/input.json"
    output_json = "output/output.json"
    debug_dir = "output/debug"

    # Garantir que as pastas necessárias existem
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
            res = process_image(path, debug_dir)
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