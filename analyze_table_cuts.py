import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from split_images_by_view import classify_image_view
from table import (
    color_frequency_key,
    detect_table,
    model_offsets_by_view,
    offset_from_color_frequency,
    offset_quad_edges,
    order_points,
)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EDGE_NAMES = ("topo", "direita", "baixo", "esquerda")
EDGE_COLORS = (
    (0, 220, 255),
    (255, 120, 0),
    (0, 255, 120),
    (220, 0, 255),
)


def collect_images(input_path):
    # Aceita uma pasta com imagens ou uma pasta com subpastas por categoria.
    input_path = Path(input_path)
    if input_path.is_file():
        return [input_path]

    direct_images = [
        path
        for path in input_path.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if direct_images:
        return sorted(direct_images)

    return sorted(
        path
        for path in input_path.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def put_text(image, text, pos, scale=0.55, color=(255, 255, 255), thickness=1):
    cv2.putText(
        image,
        text,
        pos,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 0),
        thickness + 2,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text,
        pos,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def fit_image(image, size):
    # Redimensiona mantendo proporcao e devolve tambem a escala usada.
    target_w, target_h = size
    h, w = image.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    x0 = (target_w - new_w) // 2
    y0 = (target_h - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas, scale, x0, y0


def scale_quad(quad, scale, x0, y0):
    if quad is None:
        return None
    pts = quad.reshape(-1, 2).astype(np.float64)
    pts[:, 0] = pts[:, 0] * scale + x0
    pts[:, 1] = pts[:, 1] * scale + y0
    return np.int32(pts).reshape(-1, 1, 2)


def outward_edge_data(quad):
    pts = order_points(quad.reshape(4, 2)).astype(np.float64)
    centroid = pts.mean(axis=0)
    data = []

    for i in range(4):
        p1 = pts[i]
        p2 = pts[(i + 1) % 4]
        edge = p2 - p1
        length = np.linalg.norm(edge)
        if length < 1e-6:
            data.append(None)
            continue

        edge_dir = edge / length
        normal = np.array([-edge_dir[1], edge_dir[0]])
        mid = (p1 + p2) / 2

        # Normal virada para fora do pano, nao para o centro.
        if np.dot(normal, mid - centroid) < 0:
            normal = -normal

        data.append((p1, p2, edge_dir, normal))

    return data


def edge_color_counts(hsv, p1, p2, normal, max_offset, n_samples=90):
    h_img, w_img = hsv.shape[:2]
    counts = {}
    total = 0
    max_offset = max(8, int(round(max_offset)))

    # Conta as cores numa faixa exterior ao pano, onde esperamos rail/corpo.
    for j in range(n_samples):
        t = j / max(n_samples - 1, 1)
        sample = p1 + t * (p2 - p1)

        for step in range(2, max_offset + 1):
            probe = sample + normal * step
            px, py = int(round(probe[0])), int(round(probe[1]))
            if px < 0 or py < 0 or px >= w_img or py >= h_img:
                continue

            h_val, s_val, v_val = hsv[py, px]
            if v_val > 235 and s_val < 60:
                continue

            key = color_frequency_key(hsv[py, px])
            counts[key] = counts.get(key, 0) + 1
            total += 1

    return sorted(counts.items(), key=lambda item: item[1], reverse=True), total


def edge_frequency_series(hsv, p1, p2, normal, max_offset, n_samples=90):
    h_img, w_img = hsv.shape[:2]
    max_offset = max(8, int(round(max_offset)))
    steps = np.arange(1, max_offset + 1, dtype=np.int32)

    # Para cada distancia ao pano guardamos quantas amostras caem em cada cor.
    # Isto permite desenhar um grafico X/Y:
    # X = distancia ao pano em pixeis
    # Y = frequencia relativa dessa cor nessa distancia.
    per_step_counts = []
    total_counts = {}

    for step in steps:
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
            if v_val > 235 and s_val < 60:
                continue

            key = color_frequency_key(hsv[py, px])
            counts[key] = counts.get(key, 0) + 1
            total_counts[key] = total_counts.get(key, 0) + 1
            total += 1

        per_step_counts.append((counts, total))

    top_keys = [
        key
        for key, _ in sorted(total_counts.items(), key=lambda item: item[1], reverse=True)[:4]
    ]

    series = {}
    for key in top_keys:
        values = []
        for counts, total in per_step_counts:
            values.append((counts.get(key, 0) / total) if total else 0.0)
        series[key] = values

    return steps, series


def key_to_bgr(key):
    kind = key[0]
    if kind == "dark":
        value = int(np.clip(key[1] * 18 + 9, 0, 255))
        return (value, value, value)

    if kind == "gray":
        value = int(np.clip(key[1] * 24 + 12, 0, 255))
        return (value, value, value)

    h_bin, s_bin, v_bin = key[1:]
    hsv_color = np.uint8([[
        [
            int(np.clip(h_bin * 10 + 5, 0, 179)),
            int(np.clip(s_bin * 32 + 16, 0, 255)),
            int(np.clip(v_bin * 32 + 16, 0, 255)),
        ]
    ]])
    bgr = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(x) for x in bgr)


def key_label(key):
    if key[0] == "dark":
        return f"preto {key[1]}"
    if key[0] == "gray":
        return f"cinza {key[1]}"
    return f"h{key[1]} s{key[2]} v{key[3]}"


def analyse_edges(image, carpet_quad, view):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    base_offsets = model_offsets_by_view(carpet_quad, view)
    if base_offsets is None:
        return [], None

    edge_data = outward_edge_data(carpet_quad)
    refined_offsets = []
    analyses = []

    for idx, data in enumerate(edge_data):
        if data is None:
            refined_offsets.append(base_offsets[idx])
            analyses.append(None)
            continue

        p1, p2, edge_dir, normal = data
        expected_offset = float(base_offsets[idx])
        refined_offset = offset_from_color_frequency(
            hsv,
            p1,
            p2,
            normal,
            expected_offset,
            min_offset=max(4, expected_offset * 0.12),
            cut_on_frequency_change=view in ("front", "side") and idx == 2,
            view=view,
            edge_index=idx,
        )
        counts, total = edge_color_counts(
            hsv,
            p1,
            p2,
            normal,
            max(expected_offset, refined_offset),
        )
        steps, series = edge_frequency_series(
            hsv,
            p1,
            p2,
            normal,
            max(expected_offset, refined_offset),
        )
        refined_offsets.append(refined_offset)
        analyses.append({
            "edge": EDGE_NAMES[idx],
            "edge_index": idx,
            "p1": p1,
            "p2": p2,
            "normal": normal,
            "expected_offset": expected_offset,
            "refined_offset": refined_offset,
            "counts": counts,
            "total": total,
            "steps": steps,
            "series": series,
        })

    color_quad = offset_quad_edges(carpet_quad, refined_offsets, image.shape)
    return analyses, color_quad


def draw_cut_debug(display, analyses, scale, x0, y0):
    for analysis in analyses:
        if analysis is None:
            continue

        p1 = analysis["p1"]
        p2 = analysis["p2"]
        normal = analysis["normal"]
        offset = analysis["refined_offset"]
        color = EDGE_COLORS[analysis["edge_index"]]

        # Desenha amostras do local onde o algoritmo acha que acaba a mesa.
        for j in range(9):
            t = j / 8
            sample = p1 + t * (p2 - p1)
            cut = sample + normal * offset

            sx = int(round(sample[0] * scale + x0))
            sy = int(round(sample[1] * scale + y0))
            cx = int(round(cut[0] * scale + x0))
            cy = int(round(cut[1] * scale + y0))

            cv2.line(display, (sx, sy), (cx, cy), color, 1, cv2.LINE_AA)
            cv2.circle(display, (cx, cy), 4, (0, 255, 0), -1, cv2.LINE_AA)


def draw_frequency_panel(panel, analyses):
    panel[:] = (24, 24, 24)
    put_text(panel, "Frequencia de cor por aresta", (20, 34), 0.72, (255, 255, 255), 2)
    put_text(panel, "Cores mais repetidas na faixa fora do pano", (20, 60), 0.46, (190, 190, 190), 1)

    section_h = 205
    y = 85
    for analysis in analyses:
        if analysis is None:
            continue

        edge_color = EDGE_COLORS[analysis["edge_index"]]
        expected = analysis["expected_offset"]
        refined = analysis["refined_offset"]
        total = max(analysis["total"], 1)

        cv2.rectangle(panel, (14, y - 20), (panel.shape[1] - 14, y + section_h - 28), (38, 38, 38), -1)
        cv2.line(panel, (14, y - 20), (panel.shape[1] - 14, y - 20), edge_color, 3)
        put_text(
            panel,
            f"{analysis['edge']} | modelo {expected:.1f}px | cor {refined:.1f}px",
            (24, y + 6),
            0.48,
            (255, 255, 255),
            1,
        )

        top_counts = analysis["counts"][:8]
        max_count = max((count for _, count in top_counts), default=1)
        bar_x = 145
        bar_max_w = panel.shape[1] - bar_x - 35
        row_y = y + 32

        for key, count in top_counts:
            pct = count / total
            bar_w = int(round((count / max_count) * bar_max_w))
            color = key_to_bgr(key)

            cv2.rectangle(panel, (24, row_y - 12), (54, row_y + 8), color, -1)
            cv2.rectangle(panel, (24, row_y - 12), (54, row_y + 8), (230, 230, 230), 1)
            put_text(panel, key_label(key), (64, row_y + 5), 0.38, (235, 235, 235), 1)
            cv2.rectangle(panel, (bar_x, row_y - 11), (bar_x + bar_w, row_y + 8), color, -1)
            put_text(panel, f"{pct * 100:4.1f}%", (bar_x + bar_w + 8, row_y + 5), 0.36, (220, 220, 220), 1)
            row_y += 20

        y += section_h


def draw_xy_plot(panel, analysis, box):
    x0, y0, w, h = box
    steps = analysis.get("steps")
    series = analysis.get("series", {})
    if steps is None or len(steps) == 0 or not series:
        return

    plot_x0 = x0 + 42
    plot_y0 = y0 + 14
    plot_w = w - 70
    plot_h = h - 38

    cv2.rectangle(panel, (x0, y0), (x0 + w, y0 + h), (35, 35, 35), -1)
    cv2.rectangle(panel, (plot_x0, plot_y0), (plot_x0 + plot_w, plot_y0 + plot_h), (65, 65, 65), 1)

    # Grelha horizontal: 0%, 25%, 50%, 75%, 100%.
    for pct in (0.0, 0.25, 0.5, 0.75, 1.0):
        gy = int(round(plot_y0 + plot_h - pct * plot_h))
        cv2.line(panel, (plot_x0, gy), (plot_x0 + plot_w, gy), (48, 48, 48), 1)
        put_text(panel, f"{int(pct * 100)}", (x0 + 8, gy + 4), 0.28, (175, 175, 175), 1)

    # Eixo X com o offset calculado por cor marcado a verde.
    max_step = max(int(steps[-1]), 1)
    refined = float(analysis["refined_offset"])
    refined_x = int(round(plot_x0 + np.clip(refined / max_step, 0, 1) * plot_w))
    cv2.line(panel, (refined_x, plot_y0), (refined_x, plot_y0 + plot_h), (0, 255, 0), 1)

    # Eixo base e labels.
    cv2.line(panel, (plot_x0, plot_y0 + plot_h), (plot_x0 + plot_w, plot_y0 + plot_h), (160, 160, 160), 1)
    cv2.line(panel, (plot_x0, plot_y0), (plot_x0, plot_y0 + plot_h), (160, 160, 160), 1)
    put_text(panel, "Y freq %", (x0 + 4, y0 + 12), 0.30, (210, 210, 210), 1)
    put_text(panel, "X px", (plot_x0 + plot_w - 34, y0 + h - 7), 0.28, (210, 210, 210), 1)
    put_text(panel, f"corte={refined:.0f}px", (refined_x + 4, plot_y0 + 12), 0.28, (0, 255, 0), 1)

    for key, values in series.items():
        if not values:
            continue

        color = key_to_bgr(key)
        points = []
        for step, value in zip(steps, values):
            px = int(round(plot_x0 + (float(step) / max_step) * plot_w))
            py = int(round(plot_y0 + plot_h - np.clip(value, 0.0, 1.0) * plot_h))
            points.append((px, py))

        if len(points) >= 2:
            cv2.polylines(panel, [np.array(points, dtype=np.int32)], False, color, 2, cv2.LINE_AA)

    legend_x = plot_x0 + 6
    legend_y = plot_y0 + 16
    for key in list(series.keys())[:4]:
        color = key_to_bgr(key)
        cv2.rectangle(panel, (legend_x, legend_y - 8), (legend_x + 14, legend_y + 4), color, -1)
        put_text(panel, key_label(key), (legend_x + 20, legend_y + 3), 0.28, (235, 235, 235), 1)
        legend_y += 15


def draw_frequency_panel(panel, analyses):
    panel[:] = (24, 24, 24)
    put_text(panel, "Frequencia da cor por distancia", (20, 34), 0.72, (255, 255, 255), 2)
    put_text(panel, "X=px desde o pano | Y=% da cor nessa distancia", (20, 60), 0.46, (190, 190, 190), 1)

    section_h = 155
    y = 85
    for analysis in analyses:
        if analysis is None:
            continue

        edge_color = EDGE_COLORS[analysis["edge_index"]]
        expected = analysis["expected_offset"]
        refined = analysis["refined_offset"]

        cv2.rectangle(panel, (14, y - 20), (panel.shape[1] - 14, y + section_h - 12), (38, 38, 38), -1)
        cv2.line(panel, (14, y - 20), (panel.shape[1] - 14, y - 20), edge_color, 3)
        put_text(
            panel,
            f"{analysis['edge']} | modelo {expected:.1f}px | cor {refined:.1f}px",
            (24, y + 4),
            0.45,
            (255, 255, 255),
            1,
        )
        draw_xy_plot(panel, analysis, (24, y + 14, panel.shape[1] - 48, 106))

        # Mostra tambem as 3 cores agregadas mais frequentes, para leitura rapida.
        summary_x = 28
        summary_y = y + 142
        for key, count in analysis["counts"][:3]:
            color = key_to_bgr(key)
            cv2.rectangle(panel, (summary_x, summary_y - 10), (summary_x + 18, summary_y + 6), color, -1)
            put_text(panel, key_label(key), (summary_x + 24, summary_y + 4), 0.30, (230, 230, 230), 1)
            summary_x += 132

        y += section_h


def build_report_image(image, image_path):
    view = classify_image_view(image)
    table_quad, carpet_quad, mask = detect_table(image.copy())
    if carpet_quad is None:
        report = np.zeros((720, 1280, 3), dtype=np.uint8)
        put_text(report, f"{image_path.name} | mesa nao detetada", (30, 50), 0.8, (0, 0, 255), 2)
        return report, [], view, None, None

    analyses, color_quad = analyse_edges(image, carpet_quad, view)
    if color_quad is not None:
        table_quad = color_quad

    display, scale, x0, y0 = fit_image(image, (960, 720))
    scaled_carpet = scale_quad(carpet_quad, scale, x0, y0)
    scaled_table = scale_quad(table_quad, scale, x0, y0)

    if scaled_table is not None:
        overlay = display.copy()
        cv2.fillPoly(overlay, [scaled_table], (255, 0, 0))
        display = cv2.addWeighted(overlay, 0.18, display, 0.82, 0)
        cv2.polylines(display, [scaled_table], True, (255, 0, 0), 3, cv2.LINE_AA)

    if scaled_carpet is not None:
        cv2.polylines(display, [scaled_carpet], True, (0, 255, 255), 2, cv2.LINE_AA)

    draw_cut_debug(display, analyses, scale, x0, y0)
    put_text(display, image_path.name[:70], (18, 32), 0.58, (255, 255, 255), 1)
    put_text(display, f"vista: {view} | amarelo=pano | azul=mesa | verde=cortes", (18, 60), 0.5, (230, 230, 230), 1)

    panel = np.zeros((720, 640, 3), dtype=np.uint8)
    draw_frequency_panel(panel, analyses)

    return np.hstack([display, panel]), analyses, view, table_quad, carpet_quad


def write_manifest_row(writer, image_path, view, analyses):
    for analysis in analyses:
        if analysis is None:
            continue

        dominant = analysis["counts"][:5]
        writer.writerow({
            "image": image_path.name,
            "view": view,
            "edge": analysis["edge"],
            "expected_offset_px": f"{analysis['expected_offset']:.2f}",
            "color_offset_px": f"{analysis['refined_offset']:.2f}",
            "top_colors": " | ".join(
                f"{key_label(key)}:{count}" for key, count in dominant
            ),
        })


def main():
    parser = argparse.ArgumentParser(
        description="Gera diagnosticos da delimitacao da mesa por imagem."
    )
    parser.add_argument("input", nargs="?", default="development_set")
    parser.add_argument("--output-dir", default="output/table_cut_analysis")
    args = parser.parse_args()

    image_paths = collect_images(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "analysis.csv"
    fieldnames = [
        "image",
        "view",
        "edge",
        "expected_offset_px",
        "color_offset_px",
        "top_colors",
    ]

    ok = 0
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for image_path in image_paths:
            image = cv2.imread(str(image_path))
            if image is None:
                continue

            report, analyses, view, _, _ = build_report_image(image, image_path)
            out_name = f"{image_path.stem}_analysis.jpg"
            cv2.imwrite(str(output_dir / out_name), report)
            write_manifest_row(writer, image_path, view, analyses)
            ok += 1

    print(f"Analises geradas: {ok}")
    print(output_dir.resolve())
    print(manifest_path.resolve())


if __name__ == "__main__":
    main()
