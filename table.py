import cv2
import numpy as np
def detect_table_edges(image, approx_carpet, max_scan_px=80, n_samples=20):
    """
    Finds the real table boundary by scanning outward from each carpet edge.

    Strategy:
    For each of the 4 carpet edges:
      1. Sample n_samples points evenly along the edge
      2. From each sample point, shoot a ray outward along the edge's normal
      3. Walk the ray pixel by pixel until we leave the "table color zone"
         (i.e. the pixel is no longer blue felt AND no longer the dark wood border)
      4. Collect all the transition points for this edge
      5. Fit a line through them (np.polyfit) — this is the real table edge
    Then recompute the 4 corners as intersections of the 4 fitted lines.

    Parameters:
    - image:         original BGR image
    - approx_carpet: the 4-point carpet polygon from detect_table()
    - max_scan_px:   how far outward to scan (should comfortably cover the wood border)
    - n_samples:     number of rays to cast per edge

    Returns:
    - table_quad: 4-point polygon of the full table boundary (or None on failure)
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h_img, w_img = image.shape[:2]
    pts = approx_carpet.reshape(-1, 2).astype(np.float64)
    n = len(pts)
    centroid = pts.mean(axis=0)

    def outward_normal(p1, p2):
        """Unit normal pointing away from the carpet centroid."""
        edge = p2 - p1
        length = np.linalg.norm(edge)
        if length == 0:
            return np.array([0.0, 0.0])
        edge_dir = edge / length
        normal = np.array([-edge_dir[1], edge_dir[0]])
        mid = (p1 + p2) / 2
        if np.dot(normal, mid - centroid) < 0:
            normal = -normal
        return normal

    def is_table_zone(px, py):
        """
        Returns True while the pixel is still part of the table
        (blue felt OR dark wood border).
        Returns False when we've left the table entirely (background).
        """
        if px < 0 or py < 0 or px >= w_img or py >= h_img:
            return False
        h_val, s_val, v_val = hsv[py, px]

        # Blue felt
        if 95 <= h_val <= 125 and s_val >= 100 and v_val >= 40:
            return True

        # Dark wood border: low saturation, mid-dark value, brownish hue
        # Tune these if your table border has a different color
        if s_val < 80 and 30 <= v_val <= 180:
            return True

        return False

    def line_intersect(p1, d1, p2, d2):
        """Intersection of two infinite lines (point + direction)."""
        cross = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(cross) < 1e-10:
            return None
        diff = p2 - p1
        t = (diff[0] * d2[1] - diff[1] * d2[0]) / cross
        return p1 + t * d1

    fitted_lines = []  # each entry: (point_on_line, direction_vector)

    for i in range(n):
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        normal = outward_normal(p1, p2)

        edge_dir = (p2 - p1) / np.linalg.norm(p2 - p1)

        # Sample n_samples points evenly along this edge
        transition_pts = []
        for j in range(n_samples):
            t = j / (n_samples - 1)
            sample = p1 + t * (p2 - p1)

            # Walk outward along the normal until we leave the table zone
            hit = None
            for step in range(1, max_scan_px + 1):
                probe = sample + normal * step
                px, py = int(round(probe[0])), int(round(probe[1]))
                if not is_table_zone(px, py):
                    hit = probe - normal  # step back one — last valid pixel
                    break

            if hit is not None:
                transition_pts.append(hit)

        if len(transition_pts) < 2:
            # Not enough hits — fall back to the carpet edge itself
            fitted_lines.append((p1.copy(), edge_dir.copy()))
            continue

        # Fit a line through the transition points
        # Project onto edge_dir axis, fit in the perpendicular direction
        tp = np.array(transition_pts)

        # Use PCA-style fit: fit the dominant direction of the point cloud
        mean_pt = tp.mean(axis=0)
        centered = tp - mean_pt
        _, _, vt = np.linalg.svd(centered)
        fit_dir = vt[0]  # first principal component = line direction

        # Make sure direction is consistent with the original edge direction
        if np.dot(fit_dir, edge_dir) < 0:
            fit_dir = -fit_dir

        fitted_lines.append((mean_pt, fit_dir))

    if len(fitted_lines) != 4:
        return None

    # Recompute 4 corners as intersections of adjacent fitted lines
    new_pts = []
    for i in range(4):
        p1, d1 = fitted_lines[i]
        p2, d2 = fitted_lines[(i + 1) % 4]
        pt = line_intersect(p1, d1, p2, d2)
        if pt is None:
            return None
        new_pts.append(pt)

    return np.array(new_pts, dtype=np.int32).reshape(-1, 1, 2)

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
    8. Expandir o polígono para incluir as bordas físicas da mesa

    Parâmetros:
    - image: imagem original lida com OpenCV
    - border_expand_px: píxeis a expandir para fora do pano (default: 30)

    Retorna:
    - approx_expanded: polígono expandido da mesa completa (4 pontos)
    - approx_carpet: polígono do pano apenas (4 pontos)  
    - mask: máscara binária da segmentação azul
    """

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_blue = np.array([95, 140, 60])
    upper_blue = np.array([125, 255, 255])

    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None, None, mask

    h, w = image.shape[:2]
    cx, cy = w // 2, h // 2

    best_contour = None
    best_score = -float('inf')

    for c in contours:
        area = cv2.contourArea(c)
        if area < 8000:
            continue

        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            continue

        solidity = float(area) / hull_area
        if solidity < 0.75:
            continue

        M = cv2.moments(c)
        if M["m00"] == 0:
            continue

        x = int(M["m10"] / M["m00"])
        y = int(M["m01"] / M["m00"])

        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        score = area - (dist * 100)

        if score > best_score:
            best_score = score
            best_contour = c

    if best_contour is None:
        return None, None, mask

    hull = cv2.convexHull(best_contour)

    peri = cv2.arcLength(hull, True)
    approx_carpet = None

    for i in range(1, 100):
        epsilon = (i * 0.005) * peri
        approx_temp = cv2.approxPolyDP(hull, epsilon, True)
        if len(approx_temp) == 4:
            approx_carpet = approx_temp
            break
        elif len(approx_temp) < 4:
            break

    if approx_carpet is None or len(approx_carpet) != 4:
        rect = cv2.minAreaRect(hull)
        box = cv2.boxPoints(rect)
        approx_carpet = np.int32(box).reshape(-1, 1, 2)

    # Expand outward to capture the physical border of the table
    # Scan for real table boundary instead of fixed pixel expansion
    approx_expanded = detect_table_edges(image, approx_carpet,
                                         max_scan_px=100, n_samples=100)

    # Fallback: if scanning failed, use the old fixed expansion
    if approx_expanded is None:
        #approx_expanded = expand_polygon(approx_carpet, border_expand_px=30)
        print("COULD NOT DO IT")

    return approx_expanded, approx_carpet, mask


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