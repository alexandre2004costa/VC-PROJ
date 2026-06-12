"""Task 2: deep-learning billiard-ball counting.

This script trains/evaluates a CNN regressor that predicts the total number of
annotated balls in each pool-table image and can export predictions in JSON
format for a list of input images.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from task1 import build_felt_mask, largest_contour


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_rgb_image(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to read image: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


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


def augment_image(image: np.ndarray) -> np.ndarray:
    augmented = image
    if random.random() < 0.5:
        augmented = np.ascontiguousarray(np.fliplr(augmented))

    angle = random.uniform(-8.0, 8.0)
    center = (augmented.shape[1] / 2.0, augmented.shape[0] / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    augmented = cv2.warpAffine(
        augmented,
        matrix,
        (augmented.shape[1], augmented.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    brightness = random.uniform(0.92, 1.08)
    contrast = random.uniform(0.92, 1.08)
    augmented = np.clip((augmented - 0.5) * contrast + 0.5, 0.0, 1.0)
    augmented = np.clip(augmented * brightness, 0.0, 1.0)
    return augmented


@dataclass(frozen=True)
class Sample:
    image_path: Path
    count: float


class BallCountDataset(Dataset):
    def __init__(
        self,
        samples: list[Sample],
        image_size: int,
        augment: bool = False,
        target_mean: float = 0.0,
        target_std: float = 1.0,
    ) -> None:
        self.samples = samples
        self.image_size = image_size
        self.augment = augment
        self.target_mean = target_mean
        self.target_std = target_std if target_std > 0 else 1.0

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        image = load_rgb_image(sample.image_path)
        image = preprocess_image(image, self.image_size)
        if self.augment:
            image = augment_image(image)
        tensor = torch.from_numpy(np.transpose(image, (2, 0, 1)))
        normalized_count = (sample.count - self.target_mean) / self.target_std
        target = torch.tensor([normalized_count], dtype=torch.float32)
        return tensor, target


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.regressor(self.features(x))


MODEL_FACTORIES = {
    "tiny_cnn": TinyCountCNN,
    "deep_cnn": DeepCountCNN,
}


def build_model(name: str, image_size: int) -> nn.Module:
    if name not in MODEL_FACTORIES:
        raise ValueError(f"Unknown architecture: {name}")
    return MODEL_FACTORIES[name](image_size)


def read_coco_counts(coco_json: Path, images_dir: Path) -> list[Sample]:
    with coco_json.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    counts_by_image_id: dict[int, int] = {}
    for annotation in payload["annotations"]:
        if int(annotation["category_id"]) == 0:
            continue
        image_id = int(annotation["image_id"])
        counts_by_image_id[image_id] = counts_by_image_id.get(image_id, 0) + 1

    samples: list[Sample] = []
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
        samples.append(Sample(image_path=image_path, count=float(counts_by_image_id.get(image_id, 0))))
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


def target_stats(samples: list[Sample]) -> tuple[float, float]:
    counts = np.array([sample.count for sample in samples], dtype=np.float32)
    return float(np.mean(counts)), float(np.std(counts) + 1e-6)


def make_loader(
    samples: list[Sample],
    image_size: int,
    batch_size: int,
    shuffle: bool,
    augment: bool,
    target_mean: float,
    target_std: float,
) -> DataLoader:
    dataset = BallCountDataset(
        samples,
        image_size=image_size,
        augment=augment,
        target_mean=target_mean,
        target_std=target_std,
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
) -> tuple[float, dict[str, float]]:
    model.eval()
    loss_fn = nn.SmoothL1Loss()
    losses: list[float] = []
    targets: list[float] = []
    predictions: list[float] = []

    with torch.no_grad():
        for images, counts in loader:
            images = images.to(device)
            counts = counts.to(device)
            outputs = model(images)
            loss = loss_fn(outputs, counts)
            losses.append(float(loss.item()))
            denorm_targets = counts.squeeze(1).cpu().numpy() * target_std + target_mean
            denorm_predictions = outputs.squeeze(1).cpu().numpy() * target_std + target_mean
            targets.extend(denorm_targets.tolist())
            predictions.extend(denorm_predictions.tolist())

    metrics = compute_metrics(np.array(targets, dtype=np.float32), np.array(predictions, dtype=np.float32))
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
) -> tuple[nn.Module, dict[str, float]]:
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.SmoothL1Loss()
    best_state = None
    best_val_mae = float("inf")
    best_metrics: dict[str, float] = {}
    patience = 8
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for images, counts in train_loader:
            images = images.to(device)
            counts = counts.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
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
    samples = read_coco_counts(Path(args.coco_json), Path(args.images_dir))
    train_samples, val_samples = split_samples(samples, val_ratio=args.val_ratio, seed=args.seed)
    mean_count, std_count = target_stats(train_samples)
    train_loader = make_loader(train_samples, args.image_size, args.batch_size, shuffle=True, augment=True, target_mean=mean_count, target_std=std_count)
    val_loader = make_loader(val_samples, args.image_size, args.batch_size, shuffle=False, augment=False, target_mean=mean_count, target_std=std_count)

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

    checkpoint_path = Path(args.output)
    save_checkpoint(checkpoint_path, model, args.architecture, args.image_size, metrics, mean_count, std_count)
    print(json.dumps({"checkpoint": str(checkpoint_path), "metrics": metrics}, indent=2))


def architecture_report(
    architectures: Iterable[str],
    samples: list[Sample],
    args: argparse.Namespace,
    device: torch.device,
) -> list[dict[str, float | str]]:
    results: list[dict[str, float | str]] = []
    for offset, architecture in enumerate(architectures):
        train_samples, val_samples = split_samples(samples, val_ratio=args.val_ratio, seed=args.seed + offset)
        mean_count, std_count = target_stats(train_samples)
        train_loader = make_loader(train_samples, args.image_size, args.batch_size, shuffle=True, augment=True, target_mean=mean_count, target_std=std_count)
        val_loader = make_loader(val_samples, args.image_size, args.batch_size, shuffle=False, augment=False, target_mean=mean_count, target_std=std_count)
        model = build_model(architecture, args.image_size).to(device)
        _, metrics = train_model(
            model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            target_mean=mean_count,
            target_std=std_count,
        )
        results.append({"architecture": architecture, **metrics})
    return results


def eval_command(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    samples = read_coco_counts(Path(args.coco_json), Path(args.images_dir))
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
) -> list[int]:
    predictions: list[int] = []
    model.eval()
    with torch.no_grad():
        for image_path in image_paths:
            image = load_rgb_image(image_path)
            tensor = torch.from_numpy(np.transpose(preprocess_image(image, image_size), (2, 0, 1))).unsqueeze(0)
            output = model(tensor.to(device)).squeeze().item() * target_std + target_mean
            predictions.append(max(0, int(round(output))))
    return predictions


def gather_input_images(payload: dict) -> list[Path]:
    raw_paths = payload.get("image_path") or payload.get("images") or []
    return [Path(path) for path in raw_paths]


def predict_command(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, checkpoint = load_checkpoint(Path(args.model), device)
    with Path(args.input_json).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    image_paths = gather_input_images(payload)
    predictions = predict_images(
        model,
        image_paths,
        int(checkpoint["image_size"]),
        device,
        float(checkpoint.get("target_mean", 0.0)),
        float(checkpoint.get("target_std", 1.0)),
    )
    results = [
        {"image_path": str(image_path).replace("\\", "/"), "ball_count": int(prediction)}
        for image_path, prediction in zip(image_paths, predictions)
    ]

    output_payload = {"results": results}
    with Path(args.output_json).open("w", encoding="utf-8") as handle:
        json.dump(output_payload, handle, indent=2)
    print(json.dumps(output_payload, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Task 2 CNN ball-counting pipeline.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available.")

    subparsers = parser.add_subparsers(dest="command")

    train_parser = subparsers.add_parser("train", help="Train one architecture and save a checkpoint.")
    train_parser.add_argument("--coco-json", default="development_set/_annotations.coco.json")
    train_parser.add_argument("--images-dir", default="development_set")
    train_parser.add_argument("--architecture", choices=sorted(MODEL_FACTORIES), default="deep_cnn")
    train_parser.add_argument("--output", default="output/task2/deep_cnn_ball_count.pt")
    train_parser.add_argument("--image-size", type=int, default=160)
    train_parser.add_argument("--batch-size", type=int, default=16)
    train_parser.add_argument("--epochs", type=int, default=30)
    train_parser.add_argument("--learning-rate", type=float, default=1e-3)
    train_parser.add_argument("--val-ratio", type=float, default=0.2)
    train_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    eval_parser = subparsers.add_parser("eval", help="Train/evaluate one or more architectures.")
    eval_parser.add_argument("--coco-json", default="development_set/_annotations.coco.json")
    eval_parser.add_argument("--images-dir", default="development_set")
    eval_parser.add_argument("--architecture", choices=[*sorted(MODEL_FACTORIES), "all"], default="all")
    eval_parser.add_argument("--image-size", type=int, default=160)
    eval_parser.add_argument("--batch-size", type=int, default=16)
    eval_parser.add_argument("--epochs", type=int, default=20)
    eval_parser.add_argument("--learning-rate", type=float, default=1e-3)
    eval_parser.add_argument("--val-ratio", type=float, default=0.2)
    eval_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    predict_parser = subparsers.add_parser("predict", help="Run inference from an input JSON list.")
    predict_parser.add_argument("--model", default="output/task2/deep_cnn_ball_count.pt")
    predict_parser.add_argument("--input-json", default="input.json")
    predict_parser.add_argument("--output-json", default="output.json")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not args.command:
        args.command = "predict"
        args.model = "output/task2/deep_cnn_ball_count.pt"
        args.input_json = "input.json"
        args.output_json = "output.json"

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
