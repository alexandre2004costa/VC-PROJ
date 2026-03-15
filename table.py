import cv2
import numpy as np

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