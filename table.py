import cv2
import numpy as np
def fit_line_ransac(points, edge_dir, normal, carpet_mid,
                    inlier_thresh_px=4, min_offset_px=8, n_iter=100):
    """
    Finds the offset (along `normal`) that has the most hit points within
    `inlier_thresh_px` of it — i.e. the line through the most points.

    Also enforces a minimum distance from the carpet edge (`min_offset_px`)
    so the table line never collapses back onto the carpet line.

    Returns the best offset (float), or None if no valid line found.
    """
    if len(points) < 2:
        return None

    # Project every hit point onto the normal axis → scalar offset from carpet mid
    offsets = np.array([np.dot(p - carpet_mid, normal) for p in points])

    # Only consider candidates that are far enough from the carpet edge
    valid_mask = offsets >= min_offset_px
    valid_offsets = offsets[valid_mask]

    if len(valid_offsets) == 0:
        return None

    best_offset    = None
    best_inliers   = 0

    for _ in range(n_iter):
        # Pick a random candidate offset from the valid hits
        candidate = float(np.random.choice(valid_offsets))

        # Count how many (all) offsets are within thresh of this candidate
        inliers = int(np.sum(np.abs(offsets - candidate) <= inlier_thresh_px))

        if inliers > best_inliers:
            best_inliers = inliers
            best_offset  = candidate

    # Refine: recompute mean offset of all inliers around the winner
    if best_offset is not None:
        inlier_mask    = np.abs(offsets - best_offset) <= inlier_thresh_px
        best_offset    = float(np.mean(offsets[inlier_mask]))

        # Final minimum distance check after refinement
        if best_offset < min_offset_px:
            best_offset = None

    return best_offset


def detect_table_edges(image, approx_carpet, max_scan_px=120, n_samples=50,
                       min_offset_px=15, inlier_thresh_px=10):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h_img, w_img = image.shape[:2]
    pts = approx_carpet.reshape(-1, 2).astype(np.float64)
    n = len(pts)
    centroid = pts.mean(axis=0)

    def outward_normal(p1, p2):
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
        if px < 0 or py < 0 or px >= w_img or py >= h_img:
            return False
        h_val, s_val, v_val = hsv[py, px]
        if 95 <= h_val <= 125 and s_val >= 100 and v_val >= 40:
            return True
        if s_val < 80 and 30 <= v_val <= 180:
            return True
        return False

    def line_intersect(p1, d1, p2, d2):
        cross = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(cross) < 1e-10:
            return None
        diff = p2 - p1
        t = (diff[0] * d2[1] - diff[1] * d2[0]) / cross
        return p1 + t * d1

    fitted_lines = []
    debug_rays   = []

    for i in range(n):
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        normal   = outward_normal(p1, p2)
        edge_dir = (p2 - p1) / np.linalg.norm(p2 - p1)
        carpet_mid = (p1 + p2) / 2

        transition_pts = []
        edge_rays      = []

        for j in range(n_samples):
            t      = j / (n_samples - 1)
            sample = p1 + t * (p2 - p1)
            hit    = None

            for step in range(1, max_scan_px + 1):
                probe  = sample + normal * step
                px, py = int(round(probe[0])), int(round(probe[1]))
                if not is_table_zone(px, py):
                    hit = probe - normal
                    break

            edge_rays.append((sample, hit))
            if hit is not None:
                transition_pts.append(hit)

        debug_rays.append(edge_rays)

        if len(transition_pts) < 2:
            # Not enough hits — fall back to carpet edge + minimum offset
            fallback_anchor = carpet_mid + normal * min_offset_px
            fitted_lines.append((fallback_anchor, edge_dir))
            continue

        best_offset = fit_line_ransac(
            transition_pts, edge_dir, normal, carpet_mid,
            inlier_thresh_px=inlier_thresh_px,
            min_offset_px=min_offset_px,
        )

        if best_offset is None:
            # RANSAC found nothing valid — use minimum offset as fallback
            best_offset = float(min_offset_px)

        new_anchor = carpet_mid + normal * best_offset
        fitted_lines.append((new_anchor, edge_dir))

    if len(fitted_lines) != 4:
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

    approx_expanded, debug_rays = detect_table_edges(
        image, approx_carpet,
    )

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