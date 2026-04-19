import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CATEGORIES = ("front", "side", "top_down")


def build_felt_mask(image):
    # A mesa do dataset tem felt azul. 
    # Começamos por isolar automaticamente esses tons em HSV.
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([80, 35, 45]), np.array([112, 255, 255]))

    # Fecha pequenos buracos e remove ruído, para o felt ficar como uma região
    # grande e contínua. Isto torna as medidas geométricas mais estáveis.
    kernel = np.ones((9, 9), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return mask


def largest_contour(mask):
    # A maior mancha azul deve corresponder ao felt da mesa. Objetos pequenos,
    # overlays ou reflexos ficam para trás por terem área muito menor.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def long_side_angle(rect):
    # O OpenCV devolve o ângulo do retângulo mínimo de forma pouco intuitiva.
    # Normalizamos para obter o ângulo do lado maior da mesa face à horizontal.
    (_, _), (width, height), angle = rect
    if width < height:
        angle += 90
    angle = abs(angle) % 180
    if angle > 90:
        angle = 180 - angle
    return angle


def line_orientation_ratios(mask, min_line_length):
    # As arestas da mesa ajudam a distinguir perspetivas:
    # - top-down tem sobretudo linhas horizontais/verticais;
    # - vistas laterais tendem a ter muitas diagonais por causa da perspetiva.
    edges = cv2.Canny(mask, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=80,
        minLineLength=min_line_length,
        maxLineGap=30,
    )
    if lines is None:
        return 0.0, 0.0, 0.0

    angles = []
    for line in lines[:, 0]:
        x1, y1, x2, y2 = line
        dx = x2 - x1
        dy = y2 - y1
        length = (dx * dx + dy * dy) ** 0.5
        if length < min_line_length:
            continue

        angle = abs(np.degrees(np.arctan2(dy, dx)))
        if angle > 90:
            angle = 180 - angle
        angles.append(angle)

    if not angles:
        return 0.0, 0.0, 0.0

    angles = np.array(angles)
    horizontal = float(np.mean(angles < 12))
    vertical = float(np.mean(angles > 78))
    diagonal = float(np.mean((angles >= 12) & (angles <= 78)))
    return horizontal, vertical, diagonal


def extract_view_features_from_image(image):
    # Extrai medidas visuais da mesa sem usar qualquer informacao do nome.
    # Estas features sao depois usadas pelas regras de classificacao.
    image_h, image_w = image.shape[:2]
    mask = build_felt_mask(image)
    contour = largest_contour(mask)
    if contour is None:
        return None

    contour_area = cv2.contourArea(contour)
    if contour_area <= 0:
        return None

    x, y, width, height = cv2.boundingRect(contour)
    rect = cv2.minAreaRect(contour)
    (_, _), (rect_w, rect_h), _ = rect
    long_side = max(rect_w, rect_h)
    short_side = min(rect_w, rect_h)

    moments = cv2.moments(contour)
    center_y = moments["m01"] / moments["m00"] if moments["m00"] else y + height / 2
    perimeter = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
    horizontal, vertical, diagonal = line_orientation_ratios(
        mask,
        min(image_w, image_h) // 8,
    )

    # area_ratio: quanto da imagem é ocupado pelo felt.
    # aspect_ratio: quão comprida/estreita a mesa parece.
    # extent: quão cheio é o bounding box; perto de 1 indica retângulo limpo.
    # top/bottom/center_y: posição vertical da mesa na imagem.
    # horizontal/diagonal_lines: orientação dominante das arestas detetadas.
    return {
        "area_ratio": contour_area / (image_w * image_h),
        "aspect_ratio": long_side / short_side if short_side else 0.0,
        "extent": contour_area / (width * height),
        "top": y / image_h,
        "bottom": (y + height) / image_h,
        "center_y": center_y / image_h,
        "angle": long_side_angle(rect),
        "approx_points": len(approx),
        "horizontal_lines": horizontal,
        "vertical_lines": vertical,
        "diagonal_lines": diagonal,
    }


def extract_view_features(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")
    return extract_view_features_from_image(image)


def classify_view(features):
    if features is None:
        return "unknown"

    # Vista de cima: o felt aparece como um retângulo compacto, quase sem
    # diagonais fortes. Por isso exigimos extent alto e muitas linhas horizontais.
    is_top_down_strong = (
        features["extent"] >= 0.85
        and features["horizontal_lines"] >= 0.70
        and features["diagonal_lines"] <= 0.15
    )
    # Algumas top-down mais apertadas ficam ligeiramente abaixo do limiar de
    # linhas horizontais, mas continuam muito compactas e retangulares.
    is_top_down_compact = (
        features["extent"] >= 0.93
        and 1.75 <= features["aspect_ratio"] <= 2.25
        and features["horizontal_lines"] >= 0.65
        and features["diagonal_lines"] <= 0.08
        and features["approx_points"] <= 6
    )
    if is_top_down_strong or is_top_down_compact:
        return "top_down"

    # Vista lateral: a mesa costuma parecer mais comprida/estreita, mais baixa
    # na imagem, e com diagonais fortes nas laterais por causa da perspetiva.
    # Usamos três critérios alternativos para apanhar variações de zoom/crop.
    is_side_by_shape = (
        features["area_ratio"] < 0.39
        and features["aspect_ratio"] >= 2.50
    )
    is_side_by_position = (
        features["area_ratio"] < 0.39
        and features["extent"] < 0.70
        and features["center_y"] > 0.52
    )
    is_side_by_diagonals = (
        features["area_ratio"] < 0.39
        and features["top"] > 0.18
        and features["diagonal_lines"] > 0.70
    )
    is_side_by_low_crop = (
        features["area_ratio"] < 0.20
        and features["center_y"] > 0.70
        and features["bottom"] > 0.88
        and features["extent"] < 0.72
    )

    if is_side_by_shape or is_side_by_position or is_side_by_diagonals or is_side_by_low_crop:
        return "side"

    # Se não for claramente top-down nem side, fica como front/broadcast:
    # vista mais frontal da mesa, normalmente com a borda perto do fundo.
    return "front"


def classify_image_view(image):
    return classify_view(extract_view_features_from_image(image))


def classify_image_path(image_path):
    return classify_view(extract_view_features(image_path))


def collect_images(input_dir):
    # Só considera ficheiros de imagem diretamente dentro da pasta indicada.
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def split_images(input_dir, output_dir, move=False):
    # Processa cada imagem, classifica-a visualmente e copia/move para a pasta
    # da categoria correspondente. O manifest guarda a decisão final.
    manifest = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "mode": "move" if move else "copy",
        "categories": {category: [] for category in CATEGORIES},
    }

    for image_path in collect_images(input_dir):
        view = classify_image_path(image_path)
        manifest["categories"].setdefault(view, [])
        category_dir = output_dir / view
        category_dir.mkdir(parents=True, exist_ok=True)

        destination = category_dir / image_path.name
        if move:
            shutil.move(str(image_path), str(destination))
        else:
            shutil.copy2(image_path, destination)

        manifest["categories"][view].append(image_path.name)

    return manifest


def write_manifest(manifest, output_dir):
    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest_path


def print_summary(manifest, manifest_path):
    print(f"Saved manifest: {manifest_path}")
    for category, files in manifest["categories"].items():
        print(f"{category:<8}: {len(files)}")


def main():
    parser = argparse.ArgumentParser(
        description="Split pool-table images into top_down, front, and side folders."
    )
    parser.add_argument(
        "input_dir",
        nargs="?",
        default="original",
        help="Folder containing the images to split.",
    )
    parser.add_argument(
        "--output-dir",
        default="categorized_images",
        help="Folder where category subfolders and manifest.json will be created.",
    )
    parser.add_argument(
        "--move",
        action="store_true",
        help="Move files instead of copying them.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.is_dir():
        raise SystemExit(f"Input folder does not exist: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = split_images(input_dir, output_dir, move=args.move)
    manifest_path = write_manifest(manifest, output_dir)
    print_summary(manifest, manifest_path)


if __name__ == "__main__":
    main()
