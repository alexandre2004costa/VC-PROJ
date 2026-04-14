import cv2
import numpy as np
from split_images_by_view import classify_image_view


def expand_polygon(approx, expand_px):
    pts = approx.reshape(-1, 2).astype(np.float64)
    n = len(pts)
    centroid = pts.mean(axis=0)

    offset_edges = []
    for i in range(n):
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        edge = p2 - p1
        length = np.linalg.norm(edge)
        if length == 0:
            continue

        edge_dir = edge / length
        normal = np.array([-edge_dir[1], edge_dir[0]])
        mid = (p1 + p2) / 2

        # A normal tem de apontar para fora da mesa, nao para o centro.
        if np.dot(normal, mid - centroid) < 0:
            normal = -normal

        offset_edges.append((p1 + normal * expand_px, edge_dir))

    def line_intersect(p1, d1, p2, d2):
        cross = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(cross) < 1e-10:
            return None
        diff = p2 - p1
        t = (diff[0] * d2[1] - diff[1] * d2[0]) / cross
        return p1 + t * d1

    new_pts = []
    for i in range(len(offset_edges)):
        p1, d1 = offset_edges[i]
        p2, d2 = offset_edges[(i + 1) % len(offset_edges)]
        pt = line_intersect(p1, d1, p2, d2)
        if pt is not None:
            new_pts.append(pt)

    if len(new_pts) != 4:
        return None

    return np.array(new_pts, dtype=np.int32).reshape(-1, 1, 2)


def edge_scan_settings(view, edge_mid_y, centroid_y, image_h,
                       base_max_scan_px, base_min_offset_px):
    # Nas top-down quase so vemos o topo da mesa, por isso a borda exterior
    # esta perto do pano. Expandir demasiado apanha chao/overlays.
    if view == "top_down":
        return base_max_scan_px, max(8, base_min_offset_px), False

    lower_edge = edge_mid_y >= centroid_y

    # Nas front/side a parte preta visivel aparece sobretudo nas arestas mais
    # baixas da imagem. Nessas deixamos o scan ir mais longe e aceitar preto.
    if view in ("front", "side") and lower_edge:
        view_scale = 0.13 if view == "side" else 0.11
        max_scan_px = max(base_max_scan_px, int(image_h * view_scale))
        return max_scan_px, max(8, base_min_offset_px), True

    # As arestas de cima/longe continuam mais parecidas com uma top-down:
    # procuramos a borda do rail, mas nao deixamos o preto do fundo dominar.
    if view in ("front", "side"):
        max_scan_px = max(base_max_scan_px, int(image_h * 0.10))
        return max_scan_px, base_min_offset_px, False

    return base_max_scan_px, base_min_offset_px, False


def intersect_lines(p1, d1, p2, d2):
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 1e-10:
        return None

    diff = p2 - p1
    t = (diff[0] * d2[1] - diff[1] * d2[0]) / cross
    return p1 + t * d1


def offset_quad_edges(quad, offsets, image_shape):
    pts = order_points(quad.reshape(4, 2)).astype(np.float64)
    centroid = pts.mean(axis=0)

    offset_lines = []
    for i, offset in enumerate(offsets):
        p1 = pts[i]
        p2 = pts[(i + 1) % 4]
        edge = p2 - p1
        length = np.linalg.norm(edge)
        if length < 1e-6:
            return None

        edge_dir = edge / length
        normal = np.array([-edge_dir[1], edge_dir[0]])
        mid = (p1 + p2) / 2

        # A normal correta e a que se afasta do centro do pano.
        if np.dot(normal, mid - centroid) < 0:
            normal = -normal

        offset_lines.append((mid + normal * offset, edge_dir))

    new_pts = []
    for i in range(4):
        p1, d1 = offset_lines[i]
        p2, d2 = offset_lines[(i + 1) % 4]
        pt = intersect_lines(p1, d1, p2, d2)
        if pt is None:
            return None
        new_pts.append(pt)

    h, w = image_shape[:2]
    new_pts = np.array(new_pts, dtype=np.float64)
    new_pts[:, 0] = np.clip(new_pts[:, 0], 0, w - 1)
    new_pts[:, 1] = np.clip(new_pts[:, 1], 0, h - 1)
    return np.int32(new_pts).reshape(-1, 1, 2)


def model_offsets_by_view(approx_carpet, view):
    pts = order_points(approx_carpet.reshape(4, 2)).astype(np.float64)

    top_len = np.linalg.norm(pts[1] - pts[0])
    right_len = np.linalg.norm(pts[2] - pts[1])
    bottom_len = np.linalg.norm(pts[2] - pts[3])
    left_len = np.linalg.norm(pts[3] - pts[0])

    long_side = (top_len + bottom_len) / 2
    short_side = (left_len + right_len) / 2
    if long_side <= 0 or short_side <= 0:
        return None

    # Offsets por ordem: topo, direita, baixo, esquerda.
    # A ideia e usar o pano como referencia estavel:
    # - top_down: a mesa e quase so o topo, logo a expansao e simetrica;
    # - front/side: a parte preta visivel fica sobretudo na aresta de baixo.
    if view == "top_down":
        offsets = [
            0.10 * short_side,
            0.055 * long_side,
            0.10 * short_side,
            0.055 * long_side,
        ]
    elif view == "side":
        offsets = [
            0.07 * short_side,
            0.055 * long_side,
            0.18 * short_side,
            0.065 * long_side,
        ]
    else:
        offsets = [
            0.07 * short_side,
            0.045 * long_side,
            0.18 * short_side,
            0.045 * long_side,
        ]

    return offsets


def frequency_profile_for_view(view, edge_index=None):
    # Perfil de leitura do grafico de frequencia.
    # A mesma quebra de cor nao significa a mesma coisa em todas as vistas:
    # - top_down: a borda exterior fica perto do pano e deve ser conservadora;
    # - front: a face preta aparece em baixo, mas normalmente e curta;
    # - side: a perspetiva estica a face inferior, por isso procuramos a quebra
    #   mais cedo e damos mais peso a transicoes consistentes.
    profile = {
        "palette_fraction": 0.24,
        "palette_max_px": 60,
        "smooth_window": 7,
        "baseline_min": 0.28,
        "stable_fraction": 0.08,
        "stable_min_px": 5,
        "stable_max_px": 14,
        "search_start_fraction": 0.10,
        "search_end_fraction": 0.95,
        "drop_min": 0.10,
        "drop_fraction": 0.18,
        "before_min": 0.35,
        "after_min": 0.55,
        "early_weight": 0.05,
        "search_scale": 1.22,
        "upper_scale": 1.28,
        "miss_fraction": 0.08,
        "miss_min_px": 4,
    }

    if view == "top_down":
        profile.update({
            "palette_fraction": 0.34,
            "palette_max_px": 70,
            "smooth_window": 5,
            "baseline_min": 0.24,
            "search_scale": 1.12,
            "upper_scale": 1.14,
            "miss_fraction": 0.06,
        })
    elif view == "front":
        profile.update({
            "palette_fraction": 0.18,
            "palette_max_px": 45,
            "search_start_fraction": 0.09,
            "search_end_fraction": 0.88,
            "upper_scale": 1.20,
        })
    elif view == "side":
        profile.update({
            "palette_fraction": 0.14,
            "palette_max_px": 38,
            "baseline_min": 0.24,
            "stable_fraction": 0.06,
            "search_start_fraction": 0.07,
            "search_end_fraction": 0.78,
            "drop_min": 0.08,
            "drop_fraction": 0.14,
            "before_min": 0.30,
            "after_min": 0.50,
            "early_weight": 0.09,
            "search_scale": 1.05,
            "upper_scale": 1.16,
            "miss_fraction": 0.06,
        })

    if view in ("front", "side") and edge_index == 2:
        # A aresta de baixo e a unica onde queremos parar na primeira mudanca
        # forte de frequencia. Nas outras arestas ainda queremos incluir o rail.
        profile.update({
            "search_scale": 0.92 if view == "side" else 1.00,
            "upper_scale": 0.82 if view == "side" else 0.95,
            "early_weight": 0.12 if view == "side" else 0.07,
        })

    return profile


def color_frequency_key(hsv_pixel):
    h_val, s_val, v_val = [int(x) for x in hsv_pixel]

    # Em zonas muito escuras o Hue deixa de ser estavel. Agrupamos esses
    # pixeis como "preto/cinzento escuro" para apanhar a parte preta da mesa.
    if v_val < 70 and s_val < 120:
        return ("dark", v_val // 18)

    # Rails cinzentos tambem nao devem depender muito do Hue.
    if s_val < 75:
        return ("gray", v_val // 24)

    # Para cores saturadas, quantizamos HSV. Isto reduz ruido e reflexos:
    # cores parecidas caem no mesmo balde de frequencia.
    return ("hsv", h_val // 10, s_val // 32, v_val // 32)


def collect_edge_palette(hsv, p1, p2, normal, max_offset, n_samples=70):
    h_img, w_img = hsv.shape[:2]
    counts = {}
    total = 0

    # Aprende a paleta na faixa onde esperamos que esteja a mesa. Como a faixa
    # nasce encostada ao pano, as cores mais frequentes tendem a ser rail/corpo
    # da mesa e nao o fundo.
    palette_stop = max(8, int(max_offset))
    for j in range(n_samples):
        t = j / max(n_samples - 1, 1)
        sample = p1 + t * (p2 - p1)
        for step in range(2, palette_stop + 1):
            probe = sample + normal * step
            px, py = int(round(probe[0])), int(round(probe[1]))
            if px < 0 or py < 0 or px >= w_img or py >= h_img:
                continue

            h_val, s_val, v_val = hsv[py, px]
            # Ignora letras/brilhos muito claros, que aparecem pouco e podiam
            # puxar a paleta para logos/overlays.
            if v_val > 235 and s_val < 60:
                continue

            key = color_frequency_key(hsv[py, px])
            counts[key] = counts.get(key, 0) + 1
            total += 1

    if total == 0:
        return set()

    sorted_counts = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    palette = set()
    covered = 0

    for key, count in sorted_counts:
        # Mantem as cores realmente frequentes. O limite baixo deixa entrar a
        # parte preta quando ela existe so numa das faces da mesa.
        if count / total < 0.008 and len(palette) >= 6:
            break
        palette.add(key)
        covered += count
        if covered / total >= 0.88 or len(palette) >= 16:
            break

    return palette


def key_matches_palette(key, palette):
    if key in palette:
        return True

    kind = key[0]
    if kind not in ("dark", "gray"):
        return False

    # Para preto/cinzento permitimos o balde vizinho de luminosidade, porque a
    # mesma face da mesa varia bastante com sombra e reflexo.
    key_level = key[1]
    for palette_key in palette:
        if palette_key[0] == kind and abs(palette_key[1] - key_level) <= 1:
            return True

    return False


def distance_color_counts(hsv, p1, p2, normal, max_offset, n_samples):
    h_img, w_img = hsv.shape[:2]
    counts_by_step = []

    for step in range(1, max_offset + 1):
        counts = {}
        total = 0

        for j in range(n_samples):
            t = j / max(n_samples - 1, 1)
            sample = p1 + t * (p2 - p1)
            probe = sample + normal * step
            px, py = int(round(probe[0])), int(round(probe[1]))
            if px < 0 or py < 0 or px >= w_img or py >= h_img:
                continue

            h_val, s_val, v_val = hsv[py, px]
            # Letras/reflexos claros aparecem como picos isolados e nao devem
            # definir onde acaba a mesa.
            if v_val > 235 and s_val < 60:
                continue

            key = color_frequency_key(hsv[py, px])
            counts[key] = counts.get(key, 0) + 1
            total += 1

        counts_by_step.append((counts, total))

    return counts_by_step


def dominant_palette_from_band(counts_by_step, start_step, end_step):
    counts = {}
    total = 0

    for step in range(start_step, end_step + 1):
        if step < 1 or step > len(counts_by_step):
            continue
        step_counts, step_total = counts_by_step[step - 1]
        total += step_total
        for key, count in step_counts.items():
            counts[key] = counts.get(key, 0) + count

    if total == 0:
        return set()

    palette = set()
    covered = 0
    for key, count in sorted(counts.items(), key=lambda item: item[1], reverse=True):
        palette.add(key)
        covered += count
        if len(palette) >= 4 or covered / total >= 0.75:
            break

    return palette


def palette_ratio_for_step(counts, total, palette):
    if total == 0:
        return 0.0

    matching = 0
    for key, count in counts.items():
        if key_matches_palette(key, palette):
            matching += count

    return matching / total


def dominant_key_matches_palette(counts, palette):
    if not counts:
        return False
    dominant_key = max(counts.items(), key=lambda item: item[1])[0]
    return key_matches_palette(dominant_key, palette)


def smooth_values(values, window_size=5):
    if not values:
        return []

    radius = window_size // 2
    smoothed = []
    for idx in range(len(values)):
        start = max(0, idx - radius)
        end = min(len(values), idx + radius + 1)
        smoothed.append(float(np.mean(values[start:end])))

    return smoothed


def first_stable_frequency_change(counts_by_step, expected_offset, min_offset,
                                  view="unknown", edge_index=None):
    max_offset = len(counts_by_step)
    if max_offset < 8:
        return None

    profile = frequency_profile_for_view(view, edge_index)

    # A paleta de referencia e aprendida numa faixa curta logo fora do pano:
    # isto costuma ser o rail/topo da mesa, antes da face vertical de baixo.
    band_start = 2
    band_end = min(
        max_offset,
        max(
            8,
            min(
                int(profile["palette_max_px"]),
                int(expected_offset * profile["palette_fraction"]),
            ),
        ),
    )
    reference_palette = dominant_palette_from_band(counts_by_step, band_start, band_end)
    if not reference_palette:
        return None

    ratios = [
        palette_ratio_for_step(counts, total, reference_palette)
        for counts, total in counts_by_step
    ]
    smoothed = smooth_values(ratios, window_size=int(profile["smooth_window"]))

    baseline_slice = smoothed[band_start - 1:band_end]
    baseline = float(np.median(baseline_slice)) if baseline_slice else 0.0
    if baseline < profile["baseline_min"]:
        return None

    # Comecamos a procurar depois da faixa usada para aprender a cor, mas nao
    # demasiado longe: em front/side a parte de baixo que queremos cortar pode
    # aparecer cedo, logo apos o rail.
    stable_window = max(
        int(profile["stable_min_px"]),
        min(
            int(profile["stable_max_px"]),
            int(expected_offset * profile["stable_fraction"]),
        ),
    )
    search_start = max(
        band_end + 1,
        int(min_offset),
        int(expected_offset * profile["search_start_fraction"]),
    )
    search_end = min(
        max_offset - stable_window + 1,
        max(
            search_start + stable_window,
            int(expected_offset * profile["search_end_fraction"]),
        ),
    )

    best_step = None
    best_score = -float("inf")
    min_drop = max(profile["drop_min"], baseline * profile["drop_fraction"])

    for step in range(search_start, search_end + 1):
        before = smoothed[max(0, step - stable_window - 1):step - 1]
        after = smoothed[step - 1:step - 1 + stable_window]
        if len(before) < max(3, stable_window // 2) or len(after) < stable_window:
            continue

        avg_before = float(np.mean(before))
        avg_after = float(np.mean(after))
        drop = avg_before - avg_after

        reference_before = 0
        non_reference_after = 0
        for check_step in range(max(1, step - stable_window), step):
            counts, _ = counts_by_step[check_step - 1]
            if dominant_key_matches_palette(counts, reference_palette):
                reference_before += 1

        for check_step in range(step, step + stable_window):
            counts, _ = counts_by_step[check_step - 1]
            if not dominant_key_matches_palette(counts, reference_palette):
                non_reference_after += 1

        reference_before_ratio = reference_before / stable_window
        non_reference_after_ratio = non_reference_after / stable_window

        # So aceitamos uma transicao se antes ainda parecia mesa/rail, depois
        # outra cor passa a dominar, e ha uma queda real no grafico.
        if avg_before < baseline * 0.45:
            continue
        if drop < min_drop:
            continue
        if non_reference_after_ratio < profile["after_min"]:
            continue
        if reference_before_ratio < profile["before_min"]:
            continue

        # Pontuacao: privilegia quedas fortes e mudanca dominante consistente.
        # Um pequeno bonus para cortes mais cedo evita engolir a face vertical
        # quando ha duas quebras plausiveis.
        early_bonus = 1.0 - (step / max(search_end, 1))
        score = (
            drop
            + 0.20 * non_reference_after_ratio
            + 0.10 * reference_before_ratio
            + profile["early_weight"] * early_bonus
        )

        if score > best_score:
            best_score = score
            best_step = step

    if best_step is None:
        return None

    return float(max(search_start, best_step - 1))


def offset_from_color_frequency(hsv, p1, p2, normal, expected_offset,
                                min_offset, n_samples=70,
                                cut_on_frequency_change=False,
                                view="unknown", edge_index=None):
    h_img, w_img = hsv.shape[:2]
    profile = frequency_profile_for_view(view, edge_index)
    palette_limit = expected_offset
    if cut_on_frequency_change:
        # Para o corte por mudanca de frequencia, a paleta tem de vir so do
        # topo/rail inicial. Se aprendesse a faixa toda, tambem incluiria a
        # face inferior e deixaria de ver a quebra.
        palette_limit = max(
            8,
            min(
                profile["palette_max_px"],
                expected_offset * profile["palette_fraction"],
            ),
        )

    palette = collect_edge_palette(
        hsv,
        p1,
        p2,
        normal,
        palette_limit,
        n_samples=n_samples,
    )
    if not palette:
        return expected_offset

    lower_limit = max(2, int(min_offset))
    upper_limit = max(lower_limit + 2, int(expected_offset * profile["upper_scale"]))
    if cut_on_frequency_change:
        search_limit = max(
            lower_limit + 24,
            int(expected_offset * profile["search_scale"]),
        )
    else:
        search_limit = max(
            int(expected_offset * profile["search_scale"]),
            int(expected_offset + 8),
        )
    miss_limit = max(
        int(profile["miss_min_px"]),
        int(expected_offset * profile["miss_fraction"]),
    )

    if cut_on_frequency_change:
        counts_by_step = distance_color_counts(
            hsv,
            p1,
            p2,
            normal,
            search_limit,
            n_samples,
        )
        change_offset = first_stable_frequency_change(
            counts_by_step,
            expected_offset,
            lower_limit,
            view=view,
            edge_index=edge_index,
        )
        if change_offset is not None:
            return float(np.clip(change_offset, lower_limit, upper_limit))

    offsets = []
    for j in range(n_samples):
        t = j / max(n_samples - 1, 1)
        sample = p1 + t * (p2 - p1)
        last_match = None
        misses = 0
        seen_table = False

        for step in range(1, search_limit + 1):
            probe = sample + normal * step
            px, py = int(round(probe[0])), int(round(probe[1]))
            if px < 0 or py < 0 or px >= w_img or py >= h_img:
                break

            key = color_frequency_key(hsv[py, px])
            if key_matches_palette(key, palette):
                last_match = step
                misses = 0
                if step >= lower_limit:
                    seen_table = True
                continue

            if step < lower_limit:
                continue

            misses += 1
            if seen_table and misses >= miss_limit:
                break

        if last_match is not None:
            offsets.append(float(last_match))

    if len(offsets) < max(5, n_samples // 5):
        return expected_offset

    # A mediana e mais estavel que a media quando uma mao/taco/logo atravessa
    # algumas das amostras.
    offset = float(np.median(offsets))
    return float(np.clip(offset, lower_limit, upper_limit))


def estimate_table_quad_by_view(image, approx_carpet, view, scan_quad=None):
    offsets = model_offsets_by_view(approx_carpet, view)
    if offsets is None:
        return scan_quad

    if hasattr(image, "shape") and len(image.shape) >= 2:
        image_shape = image.shape
    else:
        image_shape = image

    # Se so recebemos o shape, nao ha cores para contar; fica o modelo base.
    if not hasattr(image, "shape") or len(image.shape) < 3:
        model_quad = offset_quad_edges(approx_carpet, offsets, image_shape)
        return model_quad if model_quad is not None else scan_quad

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    pts = order_points(approx_carpet.reshape(4, 2)).astype(np.float64)
    centroid = pts.mean(axis=0)
    refined_offsets = []

    for i, expected_offset in enumerate(offsets):
        p1 = pts[i]
        p2 = pts[(i + 1) % 4]
        edge = p2 - p1
        length = np.linalg.norm(edge)
        if length < 1e-6:
            refined_offsets.append(expected_offset)
            continue

        edge_dir = edge / length
        normal = np.array([-edge_dir[1], edge_dir[0]])
        mid = (p1 + p2) / 2
        if np.dot(normal, mid - centroid) < 0:
            normal = -normal

        # Nas vistas front/side, so a aresta de baixo deve cortar na primeira
        # mudanca de frequencia. As outras arestas ainda precisam de incluir o
        # rail completo, por isso usam a continuidade da paleta.
        cut_on_change = view in ("front", "side") and i == 2

        # A frequencia de cor refina o offset esperado, mas fica limitada ao
        # intervalo plausivel para nao fugir para chao/fundo com cor parecida.
        refined_offsets.append(
            offset_from_color_frequency(
                hsv,
                p1,
                p2,
                normal,
                expected_offset,
                min_offset=max(4, expected_offset * 0.12),
                cut_on_frequency_change=cut_on_change,
                view=view,
                edge_index=i,
            )
        )

    color_quad = offset_quad_edges(approx_carpet, refined_offsets, image_shape)
    return color_quad if color_quad is not None else scan_quad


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
                       min_offset_px=15, inlier_thresh_px=10, view="unknown"):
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

    def is_table_zone(px, py, allow_dark_body=False):
        if px < 0 or py < 0 or px >= w_img or py >= h_img:
            return False
        h_val, s_val, v_val = hsv[py, px]

        # Felt azul: e a pista mais fiavel para encontrar a mesa.
        if 90 <= h_val <= 125 and s_val >= 80 and v_val >= 35:
            return True

        # Rail cinzento/escuro: inclui a borda superior da mesa.
        if s_val <= 95 and 25 <= v_val <= 210:
            return True

        # Parte preta lateral/frontal: so ativamos em arestas visiveis de
        # front/side. Mantemos a saturacao baixa para nao apanhar chao azul.
        if allow_dark_body and s_val <= 70 and 10 <= v_val <= 95:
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
        edge_max_scan, edge_min_offset, allow_dark_body = edge_scan_settings(
            view,
            carpet_mid[1],
            centroid[1],
            h_img,
            max_scan_px,
            min_offset_px,
        )

        transition_pts = []
        edge_rays      = []

        for j in range(n_samples):
            t      = j / (n_samples - 1)
            sample = p1 + t * (p2 - p1)
            hit    = None
            last_table_probe = None
            misses_after_table = 0

            for step in range(1, edge_max_scan + 1):
                probe  = sample + normal * step
                px, py = int(round(probe[0])), int(round(probe[1]))
                if is_table_zone(px, py, allow_dark_body=allow_dark_body):
                    last_table_probe = probe
                    misses_after_table = 0
                    continue

                if step < edge_min_offset:
                    continue

                # Pequenas falhas isoladas podem ser logos, buracos ou reflexos.
                # So fechamos a borda depois de alguns pixeis seguidos fora.
                misses_after_table += 1
                if misses_after_table >= 3:
                    hit = last_table_probe if last_table_probe is not None else probe - normal
                    break

            edge_rays.append((sample, hit))
            if hit is not None:
                transition_pts.append(hit)

        debug_rays.append(edge_rays)

        if len(transition_pts) < 2:
            # Not enough hits — fall back to carpet edge + minimum offset
            fallback_anchor = carpet_mid + normal * edge_min_offset
            fitted_lines.append((fallback_anchor, edge_dir))
            continue

        best_offset = fit_line_ransac(
            transition_pts, edge_dir, normal, carpet_mid,
            inlier_thresh_px=inlier_thresh_px,
            min_offset_px=edge_min_offset,
        )

        if best_offset is None:
            # RANSAC found nothing valid — use minimum offset as fallback
            best_offset = float(edge_min_offset)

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

    # Classifica a vista automaticamente; isto muda so a forma como a borda
    # exterior e procurada. A deteção do pano continua a ser visual.
    try:
        view = classify_image_view(image)
    except Exception:
        view = "unknown"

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

    scan_expanded, debug_rays = detect_table_edges(
        image, approx_carpet,
        view=view,
    )
    approx_expanded = estimate_table_quad_by_view(
        image,
        approx_carpet,
        view,
        scan_quad=scan_expanded,
    )

    # Fallback: se o scan falhar, fazemos uma expansao geometrica simples.
    # Nas front/side damos mais margem porque a parte preta da mesa e visivel.
    if approx_expanded is None:
        fallback_expand = 42 if view in ("front", "side") else 26
        approx_expanded = expand_polygon(approx_carpet, fallback_expand)

    return approx_expanded, approx_carpet, mask


def order_points(pts):
    """
    Ordena os 4 cantos usando ângulos polares em torno do centróide.
    
    Funciona em qualquer ângulo de câmara porque não depende de X/Y absolutos,
    mas sim da posição angular relativa de cada ponto ao centro do quadrilátero.
    
    Ordem de saída: [Topo-Esquerda, Topo-Direita, Baixo-Direita, Baixo-Esquerda]
    """
    pts = pts.astype("float32")
    
    # 1. Centróide do quadrilátero
    center = pts.mean(axis=0)
    
    # 2. Ângulo de cada ponto em relação ao centro (em radianos)
    #    atan2 devolve ângulos de -π a π, começando às 3h (eixo X positivo)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    
    # 3. Ordenar os pontos no sentido horário começando pelo que tem menor ângulo
    #    (que em coordenadas de imagem — Y invertido — corresponde ao Topo-Direita)
    sorted_idx = np.argsort(angles)
    pts = pts[sorted_idx]
    
    # 4. Rodar o array até o Topo-Esquerda ficar na posição 0
    #    O TL é o ponto com a menor soma X+Y (mais próximo da origem da imagem)
    sums = pts.sum(axis=1)
    tl_idx = np.argmin(sums)
    pts = np.roll(pts, -tl_idx, axis=0)
    
    # Agora a ordem é garantidamente: [TL, TR, BR, BL]
    return pts

def warp_table(image, table_quad):
    pts = table_quad.reshape(4, 2)
    rect = order_points(pts)

    maxWidth = 1000
    maxHeight = 500

    # Maps corners to rotate the table 90 degrees clockwise into the 2:1 canvas
    dst = np.array([
        [0, maxHeight - 1],            # Top-Left (image) -> Bottom-Left (warped)
        [0, 0],                        # Top-Right (image) -> Top-Left (warped)
        [maxWidth - 1, 0],             # Bottom-Right (image) -> Top-Right (warped)
        [maxWidth - 1, maxHeight - 1]  # Bottom-Left (image) -> Bottom-Right (warped)
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))

    return warped
