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


def order_corners(pts):
    """
    Ensures corners are always in order:
    [top-left, top-right, bottom-right, bottom-left]
    """
    pts = np.array(pts, dtype="float32")
    pts = pts.reshape(-1, 2)  # ← flattens (4,1,2) → (4,2)

    rect = np.zeros((4, 2), dtype="float32")

    # Top-left has smallest x+y, bottom-right has largest x+y
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # top-left
    rect[2] = pts[np.argmax(s)]  # bottom-right

    # Top-right has smallest x-y, bottom-left has largest x-y
    diff = pts[:, 0] - pts[:, 1]  # shape (4,) guaranteed
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left

    return rect


def detect_balls(image, table_quad, debug_dir, name, ext):
    """
    Detects pool balls in the ORIGINAL image, but only inside the table boundary.
    
    Steps:
    1. Create a mask from the table quadrilateral
    2. Mask out the blue felt inside the table
    3. Find circular contours
    4. Filter by size, circularity and aspect ratio
    
    Parameters:
    - image: original BGR image
    - table_quad: 4 corner points of the table [[x,y], ...]
    - debug_dir: folder to save debug outputs
    - name: base filename
    - ext: file extension
    
    Returns:
    - list of dicts: [{x, y, w, h, cx, cy}, ...]
    """

    debug_image = image.copy()
    h, w = image.shape[:2]

    # --- Step 1: Create a mask for the table area only ---
    table_mask = np.zeros((h, w), dtype=np.uint8)
    #pts = order_corners(table_quad).astype(np.int32)
    pts = table_quad.reshape(-1, 2).astype(np.int32)
    cv2.fillPoly(table_mask, [pts], 255)

    # --- Step 2: Mask out the blue felt ---
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_blue = np.array([90, 50, 50])
    upper_blue = np.array([130, 255, 255])
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # non-blue inside table = potential balls
    non_blue = cv2.bitwise_not(blue_mask)
    ball_mask = cv2.bitwise_and(non_blue, non_blue, mask=table_mask)

    # Also remove very dark regions (table rails/border)
    lower_dark = np.array([0, 0, 0])
    upper_dark = np.array([180, 255, 40])
    dark_mask = cv2.inRange(hsv, lower_dark, upper_dark)
    ball_mask = cv2.bitwise_and(ball_mask, cv2.bitwise_not(dark_mask))

    # --- Step 3: Clean up the mask ---
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ball_mask = cv2.morphologyEx(ball_mask, cv2.MORPH_OPEN, kernel)
    ball_mask = cv2.morphologyEx(ball_mask, cv2.MORPH_CLOSE, kernel)

    # --- Step 4: Find contours ---
    contours, _ = cv2.findContours(ball_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    balls = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 200 or area > 5000:
            continue

        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue

        circularity = (4 * np.pi * area) / (perimeter ** 2)
        if circularity < 0.55:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect_ratio = bw / bh
        if aspect_ratio < 0.6 or aspect_ratio > 1.4:
            continue

        cx, cy = x + bw // 2, y + bh // 2

        balls.append({
            "x": int(x), "y": int(y),
            "w": int(bw), "h": int(bh),
            "cx": int(cx), "cy": int(cy)
        })

        cv2.rectangle(debug_image, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        cv2.circle(debug_image, (cx, cy), 3, (0, 0, 255), -1)
        cv2.putText(debug_image, f"{len(balls)}", (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    # Draw table boundary for reference
    cv2.polylines(debug_image, [pts], True, (255, 0, 0), 2)

    # Save debug outputs
    cv2.imwrite(os.path.join(debug_dir, f"{name}_balls_debug{ext}"), debug_image)
    cv2.imwrite(os.path.join(debug_dir, f"{name}_ball_mask.png"), ball_mask)

    print(f"[{name}] Detected {len(balls)} balls")
    return balls


def process_image(image_path, debug_dir):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Erro a carregar imagem: {image_path}")

    table_quad, mask = detect_table(image)

    base_name = os.path.basename(image_path)
    name, ext = os.path.splitext(base_name)

    debug_path  = os.path.join(debug_dir, f"{name}_table_debug{ext}")
    mask_path   = os.path.join(debug_dir, f"{name}_mask.png")
    warped_path = os.path.join(debug_dir, f"{name}_warped{ext}")

    if table_quad is not None and len(table_quad) == 4:
        debug_image  = draw_table(image, table_quad)
        warped_table = warp_table(image, table_quad)
        balls = detect_balls(image, table_quad, debug_dir, name, ext)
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