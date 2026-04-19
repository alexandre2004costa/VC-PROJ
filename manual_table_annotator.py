import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from table_logic import warp_table


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EDGE_ORDER = ("top", "right", "bottom", "left")
POINT_ORDER = ("tl", "tr", "br", "bl")
WINDOW_NAME = "manual_table_annotator"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Manually annotate table boundaries image-by-image using four full-screen lines "
            "in top/right/bottom/left order."
        )
    )
    parser.add_argument(
        "images_dir",
        nargs="?",
        default="original",
        help="Folder with the source images. Default: original",
    )
    parser.add_argument(
        "--output-dir",
        default="output/manual_table_annotations",
        help="Folder where JSON and saved images will be written.",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=1600,
        help="Maximum display width for the annotation window.",
    )
    parser.add_argument(
        "--max-height",
        type=int,
        default=900,
        help="Maximum display height for the annotation window.",
    )
    parser.add_argument(
        "--angle-step",
        type=float,
        default=1.0,
        help="Rotation step in degrees for left/right arrows.",
    )
    parser.add_argument(
        "--angle-step-large",
        type=float,
        default=5.0,
        help="Rotation step in degrees for up/down arrows.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-annotate images even if they already exist in the output JSON.",
    )
    return parser.parse_args()


def list_images(images_dir):
    images_dir = Path(images_dir)
    if not images_dir.exists():
        raise FileNotFoundError(f"Images folder not found: {images_dir}")

    image_paths = [
        path for path in sorted(images_dir.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not image_paths:
        raise FileNotFoundError(f"No images found in: {images_dir}")
    return image_paths


def ensure_output_dirs(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "overlays").mkdir(exist_ok=True)
    (output_dir / "warped").mkdir(exist_ok=True)


def load_existing_annotations(json_path):
    if not json_path.exists():
        return {}

    with json_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    records = payload.get("images", [])
    return {record["image_name"]: record for record in records}


def save_annotations(json_path, images_dir, records_by_name):
    ordered_records = [records_by_name[name] for name in sorted(records_by_name)]
    payload = {
        "meta": {
            "images_dir": str(Path(images_dir).resolve()),
            "edge_order": list(EDGE_ORDER),
            "point_order": list(POINT_ORDER),
            "quad_description": "Quad points are saved in TL, TR, BR, BL order.",
        },
        "images": ordered_records,
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def compute_display_scale(width, height, max_width, max_height):
    scale_w = max_width / float(width)
    scale_h = max_height / float(height)
    scale = min(scale_w, scale_h, 1.0)
    return scale


def default_lines(width, height):
    return [
        {"point": np.array([width * 0.5, height * 0.15], dtype=np.float32), "angle": 0.0},
        {"point": np.array([width * 0.85, height * 0.5], dtype=np.float32), "angle": 90.0},
        {"point": np.array([width * 0.5, height * 0.85], dtype=np.float32), "angle": 0.0},
        {"point": np.array([width * 0.15, height * 0.5], dtype=np.float32), "angle": 90.0},
    ]


def line_direction(angle_deg):
    angle_rad = math.radians(angle_deg)
    return np.array([math.cos(angle_rad), math.sin(angle_rad)], dtype=np.float64)


def intersect_infinite_lines(point_a, angle_a, point_b, angle_b):
    p1 = np.array(point_a, dtype=np.float64)
    p2 = np.array(point_b, dtype=np.float64)
    d1 = line_direction(angle_a)
    d2 = line_direction(angle_b)

    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 1e-8:
        return None

    diff = p2 - p1
    t = (diff[0] * d2[1] - diff[1] * d2[0]) / cross
    return p1 + t * d1


def build_quad_from_lines(lines):
    top, right, bottom, left = lines
    intersections = {
        "tl": intersect_infinite_lines(left["point"], left["angle"], top["point"], top["angle"]),
        "tr": intersect_infinite_lines(top["point"], top["angle"], right["point"], right["angle"]),
        "br": intersect_infinite_lines(right["point"], right["angle"], bottom["point"], bottom["angle"]),
        "bl": intersect_infinite_lines(bottom["point"], bottom["angle"], left["point"], left["angle"]),
    }

    if any(value is None for value in intersections.values()):
        return None

    quad = np.array([intersections[key] for key in POINT_ORDER], dtype=np.float32)
    return quad


def quad_is_reasonable(quad, image_shape):
    if quad is None:
        return False, "Could not intersect the 4 lines."

    h, w = image_shape[:2]
    area = cv2.contourArea(quad.astype(np.float32))
    if area < max(1000.0, 0.01 * w * h):
        return False, "The resulting quad is too small."

    expanded = np.array(
        [
            [-0.25 * w, -0.25 * h],
            [1.25 * w, -0.25 * h],
            [1.25 * w, 1.25 * h],
            [-0.25 * w, 1.25 * h],
        ],
        dtype=np.float32,
    )
    for point in quad:
        inside = cv2.pointPolygonTest(expanded, (float(point[0]), float(point[1])), False)
        if inside < 0:
            return False, "At least one corner is too far outside the image."

    return True, "OK"


def line_segment_for_display(point, angle_deg, width, height):
    direction = line_direction(angle_deg)
    extent = int(math.hypot(width, height) * 2.0)
    p1 = tuple(np.round(point - direction * extent).astype(int))
    p2 = tuple(np.round(point + direction * extent).astype(int))
    ok, clipped_p1, clipped_p2 = cv2.clipLine((0, 0, width, height), p1, p2)
    if not ok:
        return None
    return clipped_p1, clipped_p2


def draw_text_block(canvas, lines):
    y = 26
    for line in lines:
        cv2.putText(
            canvas,
            line,
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        y += 24


def build_display_image(image, lines, active_idx, status_text, image_idx, total_images, scale):
    display = image.copy()
    height, width = display.shape[:2]

    colors = [
        (0, 220, 255),
        (255, 140, 0),
        (0, 255, 120),
        (220, 0, 255),
    ]

    for idx, line in enumerate(lines):
        segment = line_segment_for_display(line["point"], line["angle"], width, height)
        if segment is None:
            continue

        color = colors[idx]
        thickness = 4 if idx == active_idx else 2
        cv2.line(display, segment[0], segment[1], color, thickness, cv2.LINE_AA)

        label_pos = tuple(np.round(line["point"]).astype(int))
        cv2.circle(display, label_pos, 5 if idx == active_idx else 4, color, -1, cv2.LINE_AA)
        cv2.putText(
            display,
            f"{idx + 1}:{EDGE_ORDER[idx]}",
            (label_pos[0] + 10, label_pos[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )

    quad = build_quad_from_lines(lines)
    valid_quad, validation_message = quad_is_reasonable(quad, image.shape)
    if quad is not None:
        quad_int = np.round(quad).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(display, [quad_int], True, (255, 255, 255), 2, cv2.LINE_AA)
        for idx, point in enumerate(quad):
            cv2.circle(display, tuple(np.round(point).astype(int)), 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(
                display,
                POINT_ORDER[idx].upper(),
                (int(point[0]) + 8, int(point[1]) + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

    hud = [
        f"Image {image_idx + 1}/{total_images}  |  Active line: {active_idx + 1}/4 ({EDGE_ORDER[active_idx]})",
        "Move mouse = place line  |  Left/Right = rotate small  |  Up/Down = rotate large",
        "Enter = confirm current line (4th Enter saves and advances)  |  Delete/Backspace/R = restart image",
        "Esc/Q = save progress and quit",
        f"Status: {status_text}",
        f"Quad check: {validation_message if quad is not None else 'Waiting for all line intersections'}",
    ]

    draw_text_block(display, hud)

    if scale < 1.0:
        display = cv2.resize(
            display,
            (int(round(width * scale)), int(round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )

    return display


class ManualTableAnnotator:
    def __init__(
        self,
        image_paths,
        output_dir,
        records_by_name,
        json_path,
        max_width,
        max_height,
        angle_step,
        angle_step_large,
    ):
        self.image_paths = image_paths
        self.output_dir = output_dir
        self.records_by_name = records_by_name
        self.json_path = json_path
        self.max_width = max_width
        self.max_height = max_height
        self.angle_step = angle_step
        self.angle_step_large = angle_step_large

        self.current_image = None
        self.current_path = None
        self.current_lines = None
        self.current_scale = 1.0
        self.active_idx = 0
        self.status_text = "Place the top line, then press Enter."

    def reset_current_image(self):
        h, w = self.current_image.shape[:2]
        self.current_lines = default_lines(w, h)
        self.active_idx = 0
        self.status_text = "Place the top line, then press Enter."

    def load_image(self, image_path):
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")

        self.current_image = image
        self.current_path = image_path
        h, w = image.shape[:2]
        self.current_scale = compute_display_scale(w, h, self.max_width, self.max_height)
        self.reset_current_image()

    def on_mouse(self, event, x, y, flags, param):
        if self.current_image is None or self.current_lines is None:
            return
        if event != cv2.EVENT_MOUSEMOVE:
            return

        scale = max(self.current_scale, 1e-8)
        image_x = float(np.clip(x / scale, 0, self.current_image.shape[1] - 1))
        image_y = float(np.clip(y / scale, 0, self.current_image.shape[0] - 1))
        self.current_lines[self.active_idx]["point"] = np.array([image_x, image_y], dtype=np.float32)

    def rotate_active_line(self, delta_deg):
        line = self.current_lines[self.active_idx]
        line["angle"] = (line["angle"] + delta_deg) % 180.0

    def confirm_active_line(self):
        if self.active_idx < 3:
            self.active_idx += 1
            self.status_text = f"Line {self.active_idx} fixed. Place the {EDGE_ORDER[self.active_idx]} line."
            return False

        quad = build_quad_from_lines(self.current_lines)
        valid_quad, message = quad_is_reasonable(quad, self.current_image.shape)
        if not valid_quad:
            self.status_text = f"Cannot save: {message}"
            return False

        self.save_current_annotation(quad)
        self.status_text = "Saved. Loading next image..."
        return True

    def save_current_annotation(self, quad):
        quad = np.round(quad).astype(np.int32)
        overlay_rel = Path("overlays") / f"{self.current_path.stem}_overlay.png"
        warped_rel = Path("warped") / f"{self.current_path.stem}_warped.png"

        overlay_img = self.current_image.copy()
        cv2.polylines(overlay_img, [quad.reshape(-1, 1, 2)], True, (255, 255, 255), 3, cv2.LINE_AA)
        for idx, point in enumerate(quad):
            cv2.circle(overlay_img, tuple(point.tolist()), 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(
                overlay_img,
                POINT_ORDER[idx].upper(),
                (int(point[0]) + 8, int(point[1]) + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        warped = warp_table(self.current_image, quad)

        cv2.imwrite(str(self.output_dir / overlay_rel), overlay_img)
        cv2.imwrite(str(self.output_dir / warped_rel), warped)

        record = {
            "image_name": self.current_path.name,
            "image_path": str(self.current_path.resolve()),
            "width": int(self.current_image.shape[1]),
            "height": int(self.current_image.shape[0]),
            "edge_order": list(EDGE_ORDER),
            "point_order": list(POINT_ORDER),
            "quad_points": quad.astype(int).tolist(),
            "lines": [
                {
                    "edge": EDGE_ORDER[idx],
                    "point": [float(line["point"][0]), float(line["point"][1])],
                    "angle_deg": float(line["angle"]),
                }
                for idx, line in enumerate(self.current_lines)
            ],
            "overlay_path": str((self.output_dir / overlay_rel).resolve()),
            "warped_path": str((self.output_dir / warped_rel).resolve()),
        }
        self.records_by_name[self.current_path.name] = record
        save_annotations(self.json_path, self.current_path.parent, self.records_by_name)

    def run(self):
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW_NAME, self.on_mouse)

        for image_idx, image_path in enumerate(self.image_paths):
            self.load_image(image_path)

            while True:
                display = build_display_image(
                    self.current_image,
                    self.current_lines,
                    self.active_idx,
                    self.status_text,
                    image_idx,
                    len(self.image_paths),
                    self.current_scale,
                )
                cv2.imshow(WINDOW_NAME, display)

                key = cv2.waitKeyEx(20)
                if key == -1:
                    continue

                if key in (27, ord("q"), ord("Q")):
                    save_annotations(self.json_path, self.current_path.parent, self.records_by_name)
                    cv2.destroyAllWindows()
                    return

                if key in (8, ord("r"), ord("R"), 3014656):
                    self.reset_current_image()
                    continue

                if key in (13, 10):
                    should_advance = self.confirm_active_line()
                    if should_advance:
                        break
                    continue

                if key == 2424832:
                    self.rotate_active_line(-self.angle_step)
                    continue

                if key == 2555904:
                    self.rotate_active_line(self.angle_step)
                    continue

                if key == 2490368:
                    self.rotate_active_line(-self.angle_step_large)
                    continue

                if key == 2621440:
                    self.rotate_active_line(self.angle_step_large)
                    continue

        save_annotations(self.json_path, self.image_paths[0].parent, self.records_by_name)
        cv2.destroyAllWindows()


def main():
    args = parse_args()

    images_dir = Path(args.images_dir)
    output_dir = Path(args.output_dir)
    ensure_output_dirs(output_dir)

    json_path = output_dir / "manual_table_quads.json"
    existing_records = load_existing_annotations(json_path)
    image_paths = list_images(images_dir)

    if args.overwrite:
        selected_images = image_paths
    else:
        selected_images = [path for path in image_paths if path.name not in existing_records]

    if not selected_images:
        print("All images are already annotated. Use --overwrite to redo them.")
        return

    annotator = ManualTableAnnotator(
        image_paths=selected_images,
        output_dir=output_dir,
        records_by_name=existing_records,
        json_path=json_path,
        max_width=args.max_width,
        max_height=args.max_height,
        angle_step=args.angle_step,
        angle_step_large=args.angle_step_large,
    )
    annotator.run()


if __name__ == "__main__":
    main()
