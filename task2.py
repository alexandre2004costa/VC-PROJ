"""Task 2: deep-learning billiard-ball counting.

Self-contained, single-file pipeline: it trains/evaluates a CNN regressor that
predicts the total number of visible balls on a table, and runs inference on one
or more images, returning JSON of ``{"image": ..., "num_balls": ...}``. It has no
dependency on any other project file.

Inference example:

    python task2.py predict path/to/image.jpg another.png
    python task2.py predict path/to/folder --output-json out.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models as tv_models


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_SEED = 42
COUNTED_CATEGORY_NAMES = {"Black", "Cue", "Solid", "Striped"}
MIN_BALL_COUNT = 0.0
MAX_BALL_COUNT = 16.0
DEFAULT_DETECTOR_CACHE = Path("output/task2/detector_count_cache.json")
PROJECT_ROOT = Path(__file__).resolve().parent


# --- Self-contained table/felt utilities (inlined so this script has no task1 dependency) ---
FELT_HSV_RANGES = (
    (np.array([80, 35, 45]), np.array([112, 255, 255])),   # blue felt
    (np.array([35, 35, 45]), np.array([85, 255, 255])),    # green felt
    (np.array([113, 35, 45]), np.array([150, 255, 255])),  # purple felt
)


def largest_contour(mask: np.ndarray):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def build_felt_mask(image: np.ndarray) -> np.ndarray | None:
    """Segment the playing-felt region by trying blue/green/purple HSV ranges and
    keeping whichever yields the largest connected region."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    kernel = np.ones((9, 9), np.uint8)
    best_mask = None
    best_area = -1.0
    for lower, upper in FELT_HSV_RANGES:
        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        contour = largest_contour(mask)
        area = cv2.contourArea(contour) if contour is not None else 0.0
        if area > best_area:
            best_area = area
            best_mask = mask
    return best_mask


def estimate_ball_count(image_path: Path) -> int:
    """Lightweight classical ball-count prior: count size-filtered non-felt blobs
    inside the detected table region. Used only as the extra scalar feature for the
    ``hybrid_cnn`` architecture; the selected ResNet18 model ignores it entirely."""
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return 0
    felt = build_felt_mask(bgr)
    if felt is None:
        return 0
    table = largest_contour(felt)
    if table is None:
        return 0
    table_mask = np.zeros(felt.shape, dtype=np.uint8)
    cv2.drawContours(table_mask, [table], -1, 255, thickness=cv2.FILLED)
    table_mask = cv2.erode(table_mask, np.ones((9, 9), np.uint8), iterations=1)
    table_area = float(cv2.countNonZero(table_mask))
    if table_area <= 0:
        return 0
    candidates = cv2.bitwise_and(cv2.bitwise_not(felt), table_mask)
    candidates = cv2.morphologyEx(candidates, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(candidates, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area, max_area = table_area * 0.0008, table_area * 0.05
    count = sum(1 for c in contours if min_area <= cv2.contourArea(c) <= max_area)
    return int(min(count, int(MAX_BALL_COUNT)))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_rgb_image(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to read image: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def resolve_input_image_path(image_path: Path) -> Path:
    if image_path.exists():
        return image_path

    candidate_roots = [
        PROJECT_ROOT,
        PROJECT_ROOT / "train",
        PROJECT_ROOT / "new",
        PROJECT_ROOT / "train_combined",
    ]
    for root in candidate_roots:
        candidate = root / image_path.name
        if candidate.exists():
            return candidate

    stem_prefix = image_path.stem.split(".rf")[0]
    for root in candidate_roots:
        matches = sorted(root.glob(f"{stem_prefix}*"))
        for match in matches:
            if match.is_file() and match.suffix.lower() in IMAGE_EXTENSIONS:
                return match

    recursive_matches = sorted(PROJECT_ROOT.rglob(image_path.name))
    for match in recursive_matches:
        if match.is_file() and match.suffix.lower() in IMAGE_EXTENSIONS:
            return match

    raise FileNotFoundError(f"Could not resolve input image path: {image_path}")


def crop_table_region(rgb_image: np.ndarray, pad_ratio: float = 0.04) -> np.ndarray:
    bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    mask = build_felt_mask(bgr_image)
    contour = largest_contour(mask)
    if contour is None:
        return rgb_image

    x, y, width, height = cv2.boundingRect(contour)
    pad_x = int(width * pad_ratio)
    pad_y = int(height * pad_ratio)
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(rgb_image.shape[1], x + width + pad_x)
    y1 = min(rgb_image.shape[0], y + height + pad_y)
    cropped = rgb_image[y0:y1, x0:x1]
    return cropped if cropped.size else rgb_image


def preprocess_image(rgb_image: np.ndarray, image_size: int) -> np.ndarray:
    cropped = crop_table_region(rgb_image)
    resized = cv2.resize(cropped, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0


AUGMENT_LEVELS = ("none", "light", "heavy")


def augment_image(image: np.ndarray, level: str = "light") -> np.ndarray:
    if level == "none":
        return image

    augmented = image
    if random.random() < 0.5:
        augmented = np.ascontiguousarray(np.fliplr(augmented))

    max_angle = 8.0 if level == "light" else 20.0
    angle = random.uniform(-max_angle, max_angle)
    center = (augmented.shape[1] / 2.0, augmented.shape[0] / 2.0)
    scale = 1.0 if level == "light" else random.uniform(0.9, 1.1)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    augmented = cv2.warpAffine(
        augmented,
        matrix,
        (augmented.shape[1], augmented.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    if level == "heavy" and random.random() < 0.5:
        augmented = np.ascontiguousarray(np.flipud(augmented))

    brightness_range = 0.08 if level == "light" else 0.2
    contrast_range = 0.08 if level == "light" else 0.2
    brightness = random.uniform(1.0 - brightness_range, 1.0 + brightness_range)
    contrast = random.uniform(1.0 - contrast_range, 1.0 + contrast_range)
    augmented = np.clip((augmented - 0.5) * contrast + 0.5, 0.0, 1.0)
    augmented = np.clip(augmented * brightness, 0.0, 1.0)

    if level == "heavy":
        hsv = cv2.cvtColor(augmented.astype(np.float32), cv2.COLOR_RGB2HSV)
        hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-15.0, 15.0)) % 360.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.85, 1.15), 0.0, 1.0)
        augmented = np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), 0.0, 1.0)

        if random.random() < 0.3:
            h, w = augmented.shape[:2]
            sigma = random.uniform(0.01, 0.03)
            augmented = np.clip(augmented + np.random.normal(0.0, sigma, (h, w, 1)), 0.0, 1.0)

    return augmented.astype(np.float32)


@dataclass(frozen=True)
class Sample:
    image_path: Path
    count: float
    detector_count: float = 0.0
    source: str = "unknown"


class BallCountDataset(Dataset):
    def __init__(
        self,
        samples: list[Sample],
        image_size: int,
        augment: bool = False,
        augment_level: str = "light",
        target_mean: float = 0.0,
        target_std: float = 1.0,
        detector_mean: float = 0.0,
        detector_std: float = 1.0,
    ) -> None:
        self.samples = samples
        self.image_size = image_size
        self.augment = augment
        self.augment_level = augment_level
        self.target_mean = target_mean
        self.target_std = target_std if target_std > 0 else 1.0
        self.detector_mean = detector_mean
        self.detector_std = detector_std if detector_std > 0 else 1.0

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        image = load_rgb_image(sample.image_path)
        image = preprocess_image(image, self.image_size)
        if self.augment:
            image = augment_image(image, level=self.augment_level)
        tensor = torch.from_numpy(np.transpose(image, (2, 0, 1)))
        detector_feature = (sample.detector_count - self.detector_mean) / self.detector_std
        detector_tensor = torch.tensor([detector_feature], dtype=torch.float32)
        normalized_count = (sample.count - self.target_mean) / self.target_std
        target = torch.tensor([normalized_count], dtype=torch.float32)
        return tensor, detector_tensor, target


class TinyCountCNN(nn.Module):
    def __init__(self, image_size: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor, detector_count: torch.Tensor | None = None) -> torch.Tensor:
        return self.regressor(self.features(x))


class DeepCountCNN(nn.Module):
    def __init__(self, image_size: int) -> None:
        super().__init__()
        channels = [32, 64, 128, 128]
        blocks: list[nn.Module] = []
        in_channels = 3
        for out_channels in channels:
            blocks.extend(
                [
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                ]
            )
            in_channels = out_channels
        self.features = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d((1, 1)))
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels[-1], 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.25),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor, detector_count: torch.Tensor | None = None) -> torch.Tensor:
        return self.regressor(self.features(x))


class HybridCountCNN(nn.Module):
    def __init__(self, image_size: int) -> None:
        super().__init__()
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.regressor = nn.Sequential(
            nn.Linear(65, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.15),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor, detector_count: torch.Tensor | None = None) -> torch.Tensor:
        if detector_count is None:
            raise ValueError("HybridCountCNN requires detector_count features.")
        image_features = self.image_encoder(x)
        fused = torch.cat([image_features, detector_count], dim=1)
        return self.regressor(fused)


class ResNet18CountCNN(nn.Module):
    """Rafael's global-image regressor (ResNet18 + linear head), wired into the
    shared task2 pipeline so it trains/evaluates under the same data, split,
    augmentation and metrics as the other architectures."""

    def __init__(self, image_size: int) -> None:
        super().__init__()
        backbone = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
        backbone.fc = nn.Linear(backbone.fc.in_features, 1)
        self.backbone = backbone

    def forward(self, x: torch.Tensor, detector_count: torch.Tensor | None = None) -> torch.Tensor:
        return self.backbone(x)


MODEL_FACTORIES = {
    "tiny_cnn": TinyCountCNN,
    "deep_cnn": DeepCountCNN,
    "hybrid_cnn": HybridCountCNN,
    "resnet18_global": ResNet18CountCNN,
}


def build_model(name: str, image_size: int) -> nn.Module:
    if name not in MODEL_FACTORIES:
        raise ValueError(f"Unknown architecture: {name}")
    return MODEL_FACTORIES[name](image_size)


def image_key(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/")


def load_detector_count_cache(cache_path: Path) -> dict[str, int]:
    if not cache_path.exists():
        return {}
    with cache_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return {str(key): int(value) for key, value in payload.items()}


def save_detector_count_cache(cache_path: Path, cache: dict[str, int]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as handle:
        json.dump(cache, handle, indent=2, sort_keys=True)


def ensure_detector_counts(
    image_paths: list[Path],
    cache_path: Path,
    refresh: bool = False,
) -> dict[str, int]:
    cache = {} if refresh else load_detector_count_cache(cache_path)
    changed = False
    for image_path in image_paths:
        key = image_key(image_path)
        if key in cache:
            continue
        cache[key] = estimate_ball_count(image_path)
        changed = True
    if changed or refresh:
        save_detector_count_cache(cache_path, cache)
    return cache


def read_coco_counts(
    coco_json: Path,
    images_dir: Path,
    include_detector_counts: bool = False,
    detector_cache_path: Path = DEFAULT_DETECTOR_CACHE,
    refresh_detector_cache: bool = False,
) -> list[Sample]:
    with coco_json.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    category_name_by_id = {
        int(category["id"]): str(category["name"])
        for category in payload["categories"]
    }
    counts_by_image_id: dict[int, int] = {}
    for annotation in payload["annotations"]:
        category_id = int(annotation["category_id"])
        category_name = category_name_by_id.get(category_id, "")
        if category_name not in COUNTED_CATEGORY_NAMES:
            continue
        image_id = int(annotation["image_id"])
        counts_by_image_id[image_id] = counts_by_image_id.get(image_id, 0) + 1

    samples: list[Sample] = []
    image_paths_for_cache: list[Path] = []
    for image_info in payload["images"]:
        image_id = int(image_info["id"])
        file_name = image_info["file_name"]
        image_path = images_dir / file_name
        if not image_path.exists():
            alt_name = image_info.get("extra", {}).get("name")
            if alt_name:
                matches = list(images_dir.glob(f"{Path(alt_name).stem}*"))
                if matches:
                    image_path = matches[0]
        if not image_path.exists():
            continue
        image_paths_for_cache.append(image_path)
        source = image_info.get("extra", {}).get("source", "unknown")
        samples.append(Sample(image_path=image_path, count=float(counts_by_image_id.get(image_id, 0)), source=source))

    if include_detector_counts:
        detector_cache = ensure_detector_counts(
            image_paths_for_cache,
            cache_path=detector_cache_path,
            refresh=refresh_detector_cache,
        )
        samples = [
            Sample(
                image_path=sample.image_path,
                count=sample.count,
                detector_count=float(detector_cache[image_key(sample.image_path)]),
                source=sample.source,
            )
            for sample in samples
        ]
    return samples


def split_samples(samples: list[Sample], val_ratio: float, seed: int) -> tuple[list[Sample], list[Sample]]:
    indices = list(range(len(samples)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    val_size = max(1, int(round(len(samples) * val_ratio)))
    val_indices = set(indices[:val_size])
    train_samples = [sample for i, sample in enumerate(samples) if i not in val_indices]
    val_samples = [sample for i, sample in enumerate(samples) if i in val_indices]
    return train_samples, val_samples


def split_samples_by_source(
    samples: list[Sample], val_ratio: float, seed: int, val_source: str = "train"
) -> tuple[list[Sample], list[Sample]]:
    """Split samples so validation is drawn only from `val_source`.

    Samples from any other source (e.g. "train2") always stay in the
    training split, since they only exist to add training data and aren't
    part of the real evaluation target. Falls back to a plain split if no
    sample has `val_source`.
    """
    eligible = [sample for sample in samples if sample.source == val_source]
    rest = [sample for sample in samples if sample.source != val_source]
    if not eligible:
        return split_samples(samples, val_ratio=val_ratio, seed=seed)
    train_eligible, val_samples = split_samples(eligible, val_ratio=val_ratio, seed=seed)
    return train_eligible + rest, val_samples


def target_stats(samples: list[Sample]) -> tuple[float, float]:
    counts = np.array([sample.count for sample in samples], dtype=np.float32)
    return float(np.mean(counts)), float(np.std(counts) + 1e-6)


def detector_stats(samples: list[Sample]) -> tuple[float, float]:
    counts = np.array([sample.detector_count for sample in samples], dtype=np.float32)
    return float(np.mean(counts)), float(np.std(counts) + 1e-6)


def clamp_counts(values: np.ndarray) -> np.ndarray:
    return np.clip(values, MIN_BALL_COUNT, MAX_BALL_COUNT)


def make_loader(
    samples: list[Sample],
    image_size: int,
    batch_size: int,
    shuffle: bool,
    augment: bool,
    target_mean: float,
    target_std: float,
    detector_mean: float,
    detector_std: float,
    augment_level: str = "light",
) -> DataLoader:
    dataset = BallCountDataset(
        samples,
        image_size=image_size,
        augment=augment,
        augment_level=augment_level,
        target_mean=target_mean,
        target_std=target_std,
        detector_mean=detector_mean,
        detector_std=detector_std,
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def compute_metrics(targets: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    rounded = np.rint(predictions)
    return {
        "mae": float(np.mean(np.abs(predictions - targets))),
        "rmse": float(math.sqrt(np.mean((predictions - targets) ** 2))),
        "rounded_mae": float(np.mean(np.abs(rounded - targets))),
        "exact_accuracy": float(np.mean(rounded == targets)),
        "within_1_accuracy": float(np.mean(np.abs(rounded - targets) <= 1)),
    }


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    target_mean: float,
    target_std: float,
    samples: list[Sample] | None = None,
) -> tuple[float, dict[str, Any]]:
    model.eval()
    loss_fn = nn.SmoothL1Loss()
    losses: list[float] = []
    targets: list[float] = []
    predictions: list[float] = []

    with torch.no_grad():
        for images, detector_counts, counts in loader:
            images = images.to(device)
            detector_counts = detector_counts.to(device)
            counts = counts.to(device)
            outputs = model(images, detector_counts)
            loss = loss_fn(outputs, counts)
            losses.append(float(loss.item()))
            denorm_targets = counts.squeeze(1).cpu().numpy() * target_std + target_mean
            denorm_predictions = outputs.squeeze(1).cpu().numpy() * target_std + target_mean
            denorm_predictions = clamp_counts(denorm_predictions)
            targets.extend(denorm_targets.tolist())
            predictions.extend(denorm_predictions.tolist())

    targets_arr = np.array(targets, dtype=np.float32)
    predictions_arr = np.array(predictions, dtype=np.float32)
    metrics: dict[str, Any] = compute_metrics(targets_arr, predictions_arr)

    if samples is not None:
        sources = [sample.source for sample in samples]
        for source in sorted(set(sources)):
            mask = np.array([s == source for s in sources])
            metrics[f"by_source/{source}"] = compute_metrics(targets_arr[mask], predictions_arr[mask])
            metrics[f"by_source/{source}"]["count"] = int(mask.sum())

    return float(np.mean(losses)) if losses else 0.0, metrics


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    target_mean: float,
    target_std: float,
) -> tuple[nn.Module, dict[str, Any]]:
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.SmoothL1Loss()
    best_state = None
    best_val_mae = float("inf")
    best_metrics: dict[str, Any] = {}
    patience = 8
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for images, detector_counts, counts in train_loader:
            images = images.to(device)
            detector_counts = detector_counts.to(device)
            counts = counts.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images, detector_counts)
            loss = loss_fn(outputs, counts)
            loss.backward()
            optimizer.step()

        _, val_metrics = evaluate_model(model, val_loader, device, target_mean, target_std)
        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            best_metrics = val_metrics
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

        print(
            f"epoch={epoch:02d} val_mae={val_metrics['mae']:.3f} "
            f"val_rmse={val_metrics['rmse']:.3f} exact={val_metrics['exact_accuracy']:.3f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_metrics


def save_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    architecture: str,
    image_size: int,
    metrics: dict[str, float],
    target_mean: float,
    target_std: float,
    detector_mean: float,
    detector_std: float,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": architecture,
            "image_size": image_size,
            "state_dict": model.state_dict(),
            "metrics": metrics,
            "target_mean": target_mean,
            "target_std": target_std,
            "detector_mean": detector_mean,
            "detector_std": detector_std,
        },
        checkpoint_path,
    )


def load_checkpoint(checkpoint_path: Path, device: torch.device) -> tuple[nn.Module, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_model(checkpoint["architecture"], int(checkpoint["image_size"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    return model, checkpoint


def train_command(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    samples = read_coco_counts(
        Path(args.coco_json),
        Path(args.images_dir),
        include_detector_counts=args.use_detector_counts,
        detector_cache_path=Path(args.detector_cache),
        refresh_detector_cache=args.refresh_detector_cache,
    )
    train_samples, val_samples = split_samples_by_source(samples, val_ratio=args.val_ratio, seed=args.seed)
    mean_count, std_count = target_stats(train_samples)
    mean_detector, std_detector = detector_stats(train_samples)
    train_loader = make_loader(train_samples, args.image_size, args.batch_size, shuffle=True, augment=args.augment_level != "none", augment_level=args.augment_level, target_mean=mean_count, target_std=std_count, detector_mean=mean_detector, detector_std=std_detector)
    val_loader = make_loader(val_samples, args.image_size, args.batch_size, shuffle=False, augment=False, target_mean=mean_count, target_std=std_count, detector_mean=mean_detector, detector_std=std_detector)

    model = build_model(args.architecture, args.image_size).to(device)
    model, metrics = train_model(
        model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        target_mean=mean_count,
        target_std=std_count,
    )

    _, metrics = evaluate_model(model, val_loader, device, mean_count, std_count, samples=val_samples)

    checkpoint_path = Path(args.output)
    save_checkpoint(checkpoint_path, model, args.architecture, args.image_size, metrics, mean_count, std_count, mean_detector, std_detector)

    report = {
        "checkpoint": str(checkpoint_path),
        "architecture": args.architecture,
        "coco_json": args.coco_json,
        "images_dir": args.images_dir,
        "augment_level": args.augment_level,
        "metrics": metrics,
    }
    results_path = Path(args.results_json)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))
    print(f"\nSaved checkpoint to: {checkpoint_path}")
    print(f"Saved results to:    {results_path}")


def architecture_report(
    architectures: Iterable[str],
    samples: list[Sample],
    args: argparse.Namespace,
    device: torch.device,
) -> list[dict[str, float | str]]:
    results: list[dict[str, float | str]] = []
    for offset, architecture in enumerate(architectures):
        train_samples, val_samples = split_samples_by_source(samples, val_ratio=args.val_ratio, seed=args.seed + offset)
        mean_count, std_count = target_stats(train_samples)
        mean_detector, std_detector = detector_stats(train_samples)
        train_loader = make_loader(train_samples, args.image_size, args.batch_size, shuffle=True, augment=args.augment_level != "none", augment_level=args.augment_level, target_mean=mean_count, target_std=std_count, detector_mean=mean_detector, detector_std=std_detector)
        val_loader = make_loader(val_samples, args.image_size, args.batch_size, shuffle=False, augment=False, target_mean=mean_count, target_std=std_count, detector_mean=mean_detector, detector_std=std_detector)
        model = build_model(architecture, args.image_size).to(device)
        model, _ = train_model(
            model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            target_mean=mean_count,
            target_std=std_count,
        )
        _, metrics = evaluate_model(model, val_loader, device, mean_count, std_count, samples=val_samples)
        results.append({"architecture": architecture, **metrics})
    return results


def eval_command(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    samples = read_coco_counts(
        Path(args.coco_json),
        Path(args.images_dir),
        include_detector_counts=args.use_detector_counts,
        detector_cache_path=Path(args.detector_cache),
        refresh_detector_cache=args.refresh_detector_cache,
    )
    architectures = list(MODEL_FACTORIES) if args.architecture == "all" else [args.architecture]
    results = architecture_report(architectures, samples, args, device)
    print(json.dumps(results, indent=2))


def predict_images(
    model: nn.Module,
    image_paths: list[Path],
    image_size: int,
    device: torch.device,
    target_mean: float,
    target_std: float,
    detector_mean: float,
    detector_std: float,
    detector_cache_path: Path,
    refresh_detector_cache: bool,
    needs_detector_count: bool = True,
) -> list[int]:
    predictions: list[int] = []
    detector_cache = (
        ensure_detector_counts(image_paths, cache_path=detector_cache_path, refresh=refresh_detector_cache)
        if needs_detector_count
        else {}
    )
    model.eval()
    with torch.no_grad():
        for image_path in image_paths:
            image = load_rgb_image(image_path)
            tensor = torch.from_numpy(np.transpose(preprocess_image(image, image_size), (2, 0, 1))).unsqueeze(0)
            detector_value = float(detector_cache[image_key(image_path)]) if needs_detector_count else 0.0
            detector_tensor = torch.tensor(
                [[(detector_value - detector_mean) / max(detector_std, 1e-6)]],
                dtype=torch.float32,
                device=device,
            )
            output = model(tensor.to(device), detector_tensor).squeeze().item() * target_std + target_mean
            output = float(clamp_counts(np.array([output], dtype=np.float32))[0])
            predictions.append(int(round(output)))
    return predictions


def collect_input_images(args: argparse.Namespace) -> list[tuple[str, Path]]:
    """Build a list of (display_name, resolved_path) from positional image/folder
    arguments and/or an optional --input-json with an ``image_path``/``images`` list."""
    entries: list[tuple[str, Path]] = []
    for raw in getattr(args, "images", None) or []:
        path = Path(raw)
        if path.is_dir():
            for child in sorted(path.iterdir()):
                if child.suffix.lower() in IMAGE_EXTENSIONS:
                    entries.append((str(child).replace("\\", "/"), child))
        else:
            entries.append((str(raw).replace("\\", "/"), resolve_input_image_path(path)))
    if getattr(args, "input_json", None):
        with Path(args.input_json).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        for raw in payload.get("image_path") or payload.get("images") or []:
            entries.append((str(raw).replace("\\", "/"), resolve_input_image_path(Path(raw))))
    return entries


def predict_command(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, checkpoint = load_checkpoint(Path(args.model), device)

    image_entries = collect_input_images(args)
    if not image_entries:
        raise SystemExit(
            "No input images. Pass one or more image files / folders, e.g.\n"
            "    python task2.py predict img1.jpg img2.jpg\n"
            "or provide --input-json with an 'image_path' list."
        )

    predictions = predict_images(
        model,
        [resolved_path for _, resolved_path in image_entries],
        int(checkpoint["image_size"]),
        device,
        float(checkpoint.get("target_mean", 0.0)),
        float(checkpoint.get("target_std", 1.0)),
        float(checkpoint.get("detector_mean", 0.0)),
        float(checkpoint.get("detector_std", 1.0)),
        Path(args.detector_cache),
        args.refresh_detector_cache,
        needs_detector_count=checkpoint["architecture"] == "hybrid_cnn",
    )
    results = [
        {"image": original_path, "num_balls": int(prediction)}
        for (original_path, _), prediction in zip(image_entries, predictions)
    ]

    if getattr(args, "output_json", None):
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)
    print(json.dumps(results, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Task 2 CNN ball-counting pipeline.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available.")
    parser.add_argument("--detector-cache", default=str(DEFAULT_DETECTOR_CACHE), help="JSON cache for the built-in classical ball-count prior (only used by hybrid_cnn).")
    parser.add_argument("--refresh-detector-cache", action="store_true", help="Recompute the cached classical ball-count prior.")

    subparsers = parser.add_subparsers(dest="command")

    train_parser = subparsers.add_parser("train", help="Train one architecture and save a checkpoint.")
    train_parser.add_argument("--coco-json", default="train_combined/_annotations.coco.json")
    train_parser.add_argument("--images-dir", default="train_combined")
    train_parser.add_argument("--architecture", choices=sorted(MODEL_FACTORIES), default="resnet18_global")
    train_parser.add_argument("--output", default="output/task2/best_count_model.pth")
    train_parser.add_argument("--image-size", type=int, default=160)
    train_parser.add_argument("--batch-size", type=int, default=16)
    train_parser.add_argument("--epochs", type=int, default=30)
    train_parser.add_argument("--learning-rate", type=float, default=1e-3)
    train_parser.add_argument("--val-ratio", type=float, default=0.2)
    train_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    train_parser.add_argument("--use-detector-counts", action="store_true", default=True, help="Use the built-in classical ball-count prior as an extra feature (only affects hybrid_cnn).")
    train_parser.add_argument("--augment-level", choices=AUGMENT_LEVELS, default="heavy", help="Training augmentation strength: none, light (flip/rotate/brightness), or heavy (adds vertical flip, larger rotation/scale jitter, hue/saturation, noise).")
    train_parser.add_argument("--results-json", default="output/task2/results.json", help="Where to write the final metrics report.")

    eval_parser = subparsers.add_parser("eval", help="Train/evaluate one or more architectures.")
    eval_parser.add_argument("--coco-json", default="new/_annotations.coco.json")
    eval_parser.add_argument("--images-dir", default="development_set")
    eval_parser.add_argument("--architecture", choices=[*sorted(MODEL_FACTORIES), "all"], default="all")
    eval_parser.add_argument("--image-size", type=int, default=160)
    eval_parser.add_argument("--batch-size", type=int, default=16)
    eval_parser.add_argument("--epochs", type=int, default=20)
    eval_parser.add_argument("--learning-rate", type=float, default=1e-3)
    eval_parser.add_argument("--val-ratio", type=float, default=0.2)
    eval_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    eval_parser.add_argument("--use-detector-counts", action="store_true", default=True, help="Use the built-in classical ball-count prior as an extra feature (only affects hybrid_cnn).")
    eval_parser.add_argument("--augment-level", choices=AUGMENT_LEVELS, default="light", help="Training augmentation strength: none, light (flip/rotate/brightness), or heavy (adds vertical flip, larger rotation/scale jitter, hue/saturation, noise).")

    predict_parser = subparsers.add_parser("predict", help="Predict the ball count for one or more images.")
    predict_parser.add_argument("images", nargs="*", help="Image file(s) or folder(s) to count balls in.")
    predict_parser.add_argument("--model", default="output/task2/best_count_model.pth", help="Trained checkpoint to use.")
    predict_parser.add_argument("--input-json", default=None, help="Optional JSON file with an 'image_path' (or 'images') list, as an alternative/addition to positional images.")
    predict_parser.add_argument("--output-json", default=None, help="Optional path to also write the JSON result to.")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not args.command:
        # Default: predict. Use example_json/input.json if present, else show usage.
        args.command = "predict"
        args.model = "output/task2/best_count_model.pth"
        args.images = []
        default_input = Path("example_json/input.json")
        args.input_json = str(default_input) if default_input.exists() else None
        args.output_json = "output/output_task2.json"

    if args.command == "train":
        train_command(args)
    elif args.command == "eval":
        eval_command(args)
    elif args.command == "predict":
        predict_command(args)
    else:
        raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
