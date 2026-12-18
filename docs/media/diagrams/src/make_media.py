"""Rebuild the Task 1 visuals in docs/media from real pipeline output.

Run from the repository root (ffmpeg must be on the PATH):
    python docs/media/diagrams/src/make_media.py
"""
import glob
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
import task1  # noqa: E402

MEDIA = ROOT / "docs" / "media"
SHOTS = MEDIA / "screenshots"
FAMILY_COLORS = {
    "Solid": (0, 168, 136), "Striped": (242, 166, 0),
    "Cue": (255, 255, 255), "Black": (25, 25, 25),
}


def font(size, bold=True):
    for path, index in (("/System/Library/Fonts/Helvetica.ttc", 1 if bold else 0),
                        ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", 0)):
        try:
            return ImageFont.truetype(path, size, index=index)
        except OSError:
            pass
    return ImageFont.load_default(size)


def analyse(stem, work):
    path = glob.glob(str(ROOT / "development_set" / f"{stem}_png.rf.*"))[0]
    image = cv2.imread(path)
    result = task1.detect_ball_numbers(path, str(work / stem))
    params = task1.normalize_detect_table_params(None).copy()
    params["view"] = task1.resolve_view(image, params)
    quad, *_ = task1.detect_table(image.copy(), params)
    find = lambda suffix: cv2.imread(glob.glob(str(work / stem / f"*{suffix}"))[0])
    return {"image": image, "quad": np.asarray(quad, dtype=float).reshape(-1, 2),
            "balls": result["balls"], "mask": find("_ball_mask.png"), "top": find("_warped.jpg")}


def crop_16_9(data, margin=0.06):
    """16:9 window around the detected table, clamped to the photo."""
    height, width = data["image"].shape[:2]
    (x0, y0), (x1, y1) = data["quad"].min(0), data["quad"].max(0)
    w = max(x1 - x0, (y1 - y0) * 16 / 9) * (1 + 2 * margin)
    w = min(w, width, height * 16 / 9)
    h = w * 9 / 16
    x = np.clip((x0 + x1) / 2 - w / 2, 0, width - w)
    y = np.clip((y0 + y1) / 2 - h / 2, 0, height - h)
    return x, y, w, h


def view(bgr, box, size):
    x, y, w, h = (int(round(v)) for v in box)
    rgb = cv2.cvtColor(bgr[y:y + h, x:x + w], cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb).resize(size, Image.LANCZOS)


def draw_balls(img, balls, box, limit=None):
    img = img.copy()
    d = ImageDraw.Draw(img)
    s = img.width / box[2]
    f = font(max(11, round(img.width / 62)))
    for b in balls[:limit]:
        x0, y0 = (b["x"] - box[0]) * s, (b["y"] - box[1]) * s
        x1, y1 = x0 + b["w"] * s, y0 + b["h"] * s
        color = FAMILY_COLORS[b["family"]]
        light = b["family"] in ("Cue", "Striped")
        d.rectangle((x0 - 2, y0 - 2, x1 + 2, y1 + 2), outline=color, width=max(2, img.width // 500))
        text = "Cue" if b["family"] == "Cue" else str(b["number"] if b["number"] is not None else "?")
        tw = d.textlength(text, font=f)
        cx, th = (x0 + x1) / 2, f.size
        d.rounded_rectangle((cx - tw / 2 - 5, y0 - th - 9, cx + tw / 2 + 5, y0 - 4), 4, fill=color)
        d.text((cx, y0 - th / 2 - 6), text, font=f, anchor="mm", fill=(20, 20, 20) if light else (255, 255, 255))
    return img


def draw_quad(img, quad, box):
    img = img.copy()
    s = img.width / box[2]
    pts = [((x - box[0]) * s, (y - box[1]) * s) for x, y in quad]
    centre = np.mean(pts, axis=0)
    pts.sort(key=lambda p: np.arctan2(p[1] - centre[1], p[0] - centre[0]))
    d = ImageDraw.Draw(img)
    d.line(pts + pts[:2], fill=(0, 230, 118), width=max(3, img.width // 260), joint="curve")
    for x, y in pts:
        r = img.width / 130
        d.ellipse((x - r, y - r, x + r, y + r), fill=(0, 230, 118), outline=(255, 255, 255), width=2)
    return img


def letterbox(bgr, size):
    img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    scale = min(size[0] / img.width, size[1] / img.height)
    img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    out = Image.new("RGB", size, (16, 18, 22))
    out.paste(img, ((size[0] - img.width) // 2, (size[1] - img.height) // 2))
    return out


def caption(img, step, text):
    img = img.copy()
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    f = font(19)
    w = d.textlength(text, font=f)
    y = img.height - 46
    d.rounded_rectangle((14, y, 14 + w + 52, y + 34), 17, fill=(12, 14, 18, 225))
    d.ellipse((19, y + 5, 43, y + 29), fill=(37, 125, 224, 255))
    d.text((31, y + 17), str(step), font=font(15), anchor="mm", fill="white")
    d.text((52, y + 17), text, font=f, anchor="lm", fill="white")
    return Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")


def make_hero(data, work):
    size = (800, 450)
    box = crop_16_9(data)
    photo = view(data["image"], box, size)
    n = len(data["balls"])
    numbers = lambda k: caption(draw_balls(photo, data["balls"], box, k), 5, f"Locate and label: {k} balls")
    stages = [
        caption(photo, 1, "Broadcast frame"),
        caption(draw_quad(photo, data["quad"], box), 2, "Find the table edges"),
        caption(letterbox(data["top"], size), 3, "Warp to a top view"),
        caption(view(data["mask"], box, size), 4, "Segment what is not felt"),
        numbers(0),
    ]
    frames = []
    for i, stage in enumerate(stages):
        if i:
            for k in range(1, 7):
                x = round(size[0] * k / 7)
                mix = stages[i - 1].copy()
                mix.paste(stage.crop((0, 0, x, size[1])), (0, 0))
                ImageDraw.Draw(mix).line((x, 0, x, size[1]), fill=(255, 255, 255), width=3)
                frames.append(mix)
        frames += [stage] * (14 if i < 4 else 2)
    for k in range(1, n + 1):
        frames += [numbers(k)] * 2
    frames += [numbers(n)] * 28
    folder = work / "frames"
    folder.mkdir()
    for i, frame in enumerate(frames):
        frame.save(folder / f"{i:04d}.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "10", "-i", str(folder / "%04d.png"),
                    "-vf", "split[a][b];[a]palettegen=max_colors=200[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                    str(MEDIA / "hero.gif")], check=True)


def make_thumbnail(data):
    size = (1280, 720)
    box = crop_16_9(data)
    img = draw_balls(view(data["image"], box, size), data["balls"], box).convert("RGBA")
    shade = np.zeros((size[1], size[0], 4), np.uint8)
    shade[..., :3] = (10, 12, 16)
    shade[..., 3] = (np.clip((np.arange(size[1]) - 470) / 170, 0, 1) * 235).astype(np.uint8)[:, None]
    img = Image.alpha_composite(img, Image.fromarray(shade, "RGBA"))
    d = ImageDraw.Draw(img)
    d.text((48, 618), "8-Ball Pool Vision", font=font(60), anchor="lm", fill="white")
    d.text((50, 672), "Detect, classify, count and compare pool tables", font=font(27, False), anchor="lm", fill=(205, 212, 220))
    img.convert("RGB").save(MEDIA / "thumbnail.png", optimize=True)


def main():
    SHOTS.mkdir(parents=True, exist_ok=True)
    size = (1280, 720)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        data = {stem: analyse(stem, work) for stem in ("19a", "25f", "15t")}
        for name, stem in (("01-diagonal-view", "19a"), ("02-front-view", "25f"), ("03-top-view", "15t")):
            box = crop_16_9(data[stem])
            draw_balls(view(data[stem]["image"], box, size), data[stem]["balls"], box).save(SHOTS / f"{name}.png", optimize=True)
        hero = data["19a"]
        box = crop_16_9(hero)
        draw_quad(view(hero["image"], box, size), hero["quad"], box).save(SHOTS / "04-table-edges.png", optimize=True)
        Image.fromarray(cv2.cvtColor(hero["top"], cv2.COLOR_BGR2RGB)).save(SHOTS / "05-warped-table.png", optimize=True)
        view(hero["mask"], box, size).save(SHOTS / "06-ball-mask.png", optimize=True)
        make_thumbnail(hero)
        make_hero(hero, work)


if __name__ == "__main__":
    main()
