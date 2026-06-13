"""Task 2: deep-learning billiard-ball counting.

This script trains/evaluates a CNN regressor that predicts the total number of
balls visible on the table and can export predictions in JSON format for a list
of input images.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
import os

from task1 import (
    AREA_MAX,
    AREA_MIN,
    ASPECT_MAX,
    ASPECT_MIN,
    CIRCULARITY_MIN,
    DARK_S_MAX,
    DARK_V_MAX,
    ERODE_TABLE,
    FELT_H_MARGIN,
    FELT_S_MARGIN,
    FELT_V_MARGIN,
    MORPH_KERNEL,
    build_felt_mask,
    largest_contour,
    process_image,
)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_SEED = 42
COUNTED_CATEGORY_NAMES = {
    "Black", "Cue", "Solid", "Striped",  # Mantém os antigos por segurança
    "Break", "Cue_Ball", "Eight", "Five", "Four", "Nine", 
    "Object_Ball", "One", "Seven", "Six", "Three", "Two"
}
MIN_BALL_COUNT = 0.0
MAX_BALL_COUNT = 16.0
DEFAULT_TASK1_CACHE = Path("output/task2/task1_count_cache.json")
DEFAULT_TASK1_DEBUG_DIR = Path("output/task2/task1_count_debug")


import numpy as np
import scipy.ndimage as ndimage

def generate_density_map(image_shape, bboxes, scale_factor):
    density_map = np.zeros(image_shape, dtype=np.float32)
    valid_peaks = 0 # <--- A VARIÁVEL QUE FALTAVA
    
    for bbox in bboxes:
        x, y, w, h = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        cx = int((x + w / 2) * scale_factor[0])
        cy = int((y + h / 2) * scale_factor[1])
        
        if 0 <= cy < image_shape[0] and 0 <= cx < image_shape[1]:
            density_map[cy, cx] = 1.0
            valid_peaks += 1 # <--- CONTAR APENAS AS BOLAS VISÍVEIS!
            
    density_map = ndimage.gaussian_filter(density_map, sigma=3, mode='constant')
    
    map_sum = np.sum(density_map)
    # Multiplicar a massa do mapa APENAS pelas bolas que realmente lá estão
    if map_sum > 0 and valid_peaks > 0:
        density_map = density_map * (valid_peaks / map_sum)

    return density_map

import torch
import torch.nn as nn

import torchvision.models as models

class ResNetCount(nn.Module):
    def __init__(self, image_size: int = 256):
        super().__init__()
        # 1. Carregamos o "cérebro" da ResNet18 pré-treinada
        self.resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        
        # 2. Substituímos a última camada (que era de classificação) por uma de regressão
        num_ftrs = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Linear(num_ftrs, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1) # Cospe exatamente 1 número contínuo (ex: 8.4 bolas)
        )

    def forward(self, x: torch.Tensor, detector_count: torch.Tensor | None = None) -> torch.Tensor:
        return self.resnet(x)


class DensityCountNet(nn.Module):
    def __init__(self, image_size: int = 160): # Adicionado para compatibilidade
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2), # 160 -> 80
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2), # 80 -> 40
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
        )
        self.density_head = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 1, kernel_size=1) 
        )

    # Ignoramos o detector_count nesta arquitetura puramente visual
    def forward(self, x: torch.Tensor, detector_count: torch.Tensor | None = None) -> torch.Tensor:
        x = self.features(x)
        density_map = self.density_head(x)
        return density_map

class UNetDensity(nn.Module):
    def __init__(self, image_size: int = 256):
        super().__init__()
        # Mini U-Net otimizada para datasets pequenos (~250 imagens)
        # Usamos InstanceNorm2d para evitar o "Background Glow" na inferência
        
        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                nn.InstanceNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.Dropout2d(0.1) # Impede a rede de decorar as bordas da mesa
            )

        # Reduzimos drasticamente o número de canais para não fazer overfit
        self.enc1 = conv_block(3, 32)
        self.pool1 = nn.MaxPool2d(2)
        
        self.enc2 = conv_block(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        
        self.mid = conv_block(64, 128)
        
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec1 = conv_block(128 + 64, 64)
        
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec2 = conv_block(64 + 32, 32)
        
        self.final = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x: torch.Tensor, detector_count: torch.Tensor | None = None) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        
        m = self.mid(self.pool2(e2))
        
        d1 = self.dec1(torch.cat([self.up1(m), e2], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d1), e1], dim=1))
        
        return torch.relu(self.final(d2))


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
    bboxes: list[list[float]] # NOVO: Guarda as coordenadas das bolas
    detector_count: float = 0.0


class BallCountDataset(Dataset):
    def __init__(
        self,
        samples: list[Sample],
        image_size: int,
        augment: bool = False,
        target_mean: float = 0.0,
        target_std: float = 1.0,
        detector_mean: float = 0.0,
        detector_std: float = 1.0,
    ) -> None:
        self.samples = samples
        self.image_size = image_size
        self.augment = augment
        self.target_mean = target_mean
        self.target_std = target_std if target_std > 0 else 1.0
        self.detector_mean = detector_mean
        self.detector_std = detector_std if detector_std > 0 else 1.0

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        image = load_rgb_image(sample.image_path)
        
        # O pre-processamento e augmentation continuam iguais (sem os mapas de densidade)
        image = preprocess_image(image, self.image_size)
        if self.augment:
            image = augment_image(image)
            
        tensor = torch.from_numpy(np.transpose(image, (2, 0, 1)))
        
        detector_feature = (sample.detector_count - self.detector_mean) / self.detector_std
        detector_tensor = torch.tensor([detector_feature], dtype=torch.float32)
        
        # O target é apenas o número de bolas!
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


MODEL_FACTORIES = {
    "tiny_cnn": TinyCountCNN,
    "deep_cnn": DeepCountCNN,
    "hybrid_cnn": HybridCountCNN,
    "density_net": DensityCountNet, # <-- NOVO AQUI
    "unet_density": UNetDensity,
    "resnet_count": ResNetCount,
}


def build_model(name: str, image_size: int) -> nn.Module:
    if name not in MODEL_FACTORIES:
        raise ValueError(f"Unknown architecture: {name}")
    return MODEL_FACTORIES[name](image_size)


def image_key(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/")


def resolve_task1_detector_count(image_path: Path, debug_dir: Path) -> int:
    with contextlib.redirect_stdout(io.StringIO()):
        result = process_image(
            str(image_path),
            str(debug_dir),
            felt_h_margin=FELT_H_MARGIN,
            felt_s_margin=FELT_S_MARGIN,
            felt_v_margin=FELT_V_MARGIN,
            dark_s_max=DARK_S_MAX,
            dark_v_max=DARK_V_MAX,
            erode_table=ERODE_TABLE,
            morph_kernel=MORPH_KERNEL,
            area_min=AREA_MIN,
            area_max=AREA_MAX,
            circularity_min=CIRCULARITY_MIN,
            aspect_min=ASPECT_MIN,
            aspect_max=ASPECT_MAX,
        )
    return int(result["num_balls"])


def load_task1_count_cache(cache_path: Path) -> dict[str, int]:
    if not cache_path.exists():
        return {}
    with cache_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return {str(key): int(value) for key, value in payload.items()}


def save_task1_count_cache(cache_path: Path, cache: dict[str, int]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as handle:
        json.dump(cache, handle, indent=2, sort_keys=True)


def ensure_task1_counts(
    image_paths: list[Path],
    cache_path: Path,
    debug_dir: Path,
    refresh: bool = False,
) -> dict[str, int]:
    cache = {} if refresh else load_task1_count_cache(cache_path)
    debug_dir.mkdir(parents=True, exist_ok=True)
    changed = False
    for image_path in image_paths:
        key = image_key(image_path)
        if key in cache:
            continue
        cache[key] = resolve_task1_detector_count(image_path, debug_dir)
        changed = True
    if changed or refresh:
        save_task1_count_cache(cache_path, cache)
    return cache


def read_coco_counts(
    coco_json: Path,
    images_dir: Path,
    include_task1_counts: bool = False,
    task1_cache_path: Path = DEFAULT_TASK1_CACHE,
    task1_debug_dir: Path = DEFAULT_TASK1_DEBUG_DIR,
    refresh_task1_cache: bool = False,
) -> list[Sample]:
    with coco_json.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    category_name_by_id = {
        int(category["id"]): str(category["name"])
        for category in payload["categories"]
    }
    counts_by_image_id: dict[int, int] = {}
    bboxes_by_image_id: dict[int, list[list[float]]] = {} # NOVO

    for annotation in payload["annotations"]:
        category_id = int(annotation["category_id"])
        
        # Ignorar os malditos "Dots" e categorias inválidas!
        if category_id == 3: 
            continue
            
        category_name = category_name_by_id.get(category_id, "")
        if category_name not in COUNTED_CATEGORY_NAMES:
            continue
            
        image_id = int(annotation["image_id"])
        counts_by_image_id[image_id] = counts_by_image_id.get(image_id, 0) + 1

        if image_id not in bboxes_by_image_id:
            bboxes_by_image_id[image_id] = []
        bboxes_by_image_id[image_id].append(annotation["bbox"]) # Guardar a bbox [x, y, w, h]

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
        
        # NOVO: Guardar as bboxes no Sample
        samples.append(Sample(
            image_path=image_path, 
            count=float(counts_by_image_id.get(image_id, 0)),
            bboxes=bboxes_by_image_id.get(image_id, [])
        ))

    if include_task1_counts:
        detector_cache = ensure_task1_counts(
            image_paths_for_cache,
            cache_path=task1_cache_path,
            debug_dir=task1_debug_dir,
            refresh=refresh_task1_cache,
        )
        samples = [
            Sample(
                image_path=sample.image_path,
                count=sample.count,
                bboxes=sample.bboxes,  # <-- SÓ ADICIONAR ESTA LINHA AQUI
                detector_count=float(detector_cache[image_key(sample.image_path)]),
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
) -> DataLoader:
    dataset = BallCountDataset(
        samples,
        image_size=image_size,
        augment=augment,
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
) -> tuple[float, dict[str, float]]:
    model.eval()
    loss_fn = nn.MSELoss() # Mudou para MSE
    losses: list[float] = []
    targets: list[float] = []
    predictions: list[float] = []

    with torch.no_grad():
        for images, detector_counts, density_targets in loader:
            images = images.to(device)
            detector_counts = detector_counts.to(device)
            density_targets = density_targets.to(device)
            
            outputs = model(images, detector_counts)
            loss = loss_fn(outputs, density_targets)
            losses.append(float(loss.item()))
            
            # Contar o número de bolas somando todos os píxeis do mapa!
            pred_counts = torch.sum(outputs, dim=(1, 2, 3)).cpu().numpy()
            true_counts = torch.sum(density_targets, dim=(1, 2, 3)).cpu().numpy()
            
            targets.extend(true_counts.tolist())
            predictions.extend(pred_counts.tolist())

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
    loss_fn = nn.MSELoss() # Mudou para MSE
    best_state = None
    best_val_mae = float("inf")
    best_metrics: dict[str, float] = {}
    patience = 8
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for images, detector_counts, density_targets in train_loader:
            images = images.to(device)
            detector_counts = detector_counts.to(device)
            density_targets = density_targets.to(device)
            
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images, detector_counts)
            loss = loss_fn(outputs, density_targets)
            loss.backward()
            # ---> NOVO: Cinto de segurança para os gradientes (Gradient Clipping)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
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
        include_task1_counts=args.use_task1_counts,
        task1_cache_path=Path(args.task1_cache),
        task1_debug_dir=Path(args.task1_debug_dir),
        refresh_task1_cache=args.refresh_task1_cache,
    )
    train_samples, val_samples = split_samples(samples, val_ratio=args.val_ratio, seed=args.seed)
    mean_count, std_count = target_stats(train_samples)
    mean_detector, std_detector = detector_stats(train_samples)
    train_loader = make_loader(train_samples, args.image_size, args.batch_size, shuffle=True, augment=True, target_mean=mean_count, target_std=std_count, detector_mean=mean_detector, detector_std=std_detector)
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

    checkpoint_path = Path(args.output)
    save_checkpoint(checkpoint_path, model, args.architecture, args.image_size, metrics, mean_count, std_count, mean_detector, std_detector)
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
        mean_detector, std_detector = detector_stats(train_samples)
        train_loader = make_loader(train_samples, args.image_size, args.batch_size, shuffle=True, augment=True, target_mean=mean_count, target_std=std_count, detector_mean=mean_detector, detector_std=std_detector)
        val_loader = make_loader(val_samples, args.image_size, args.batch_size, shuffle=False, augment=False, target_mean=mean_count, target_std=std_count, detector_mean=mean_detector, detector_std=std_detector)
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
    samples = read_coco_counts(
        Path(args.coco_json),
        Path(args.images_dir),
        include_task1_counts=args.use_task1_counts,
        task1_cache_path=Path(args.task1_cache),
        task1_debug_dir=Path(args.task1_debug_dir),
        refresh_task1_cache=args.refresh_task1_cache,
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
    task1_cache_path: Path,
    task1_debug_dir: Path,
    refresh_task1_cache: bool,
) -> list[int]:
    predictions: list[int] = []
    detector_cache = ensure_task1_counts(
        image_paths,
        cache_path=task1_cache_path,
        debug_dir=task1_debug_dir,
        refresh=refresh_task1_cache,
    )
    model.eval()
    with torch.no_grad():
        for image_path in image_paths:
            image = load_rgb_image(image_path)
            tensor = torch.from_numpy(np.transpose(preprocess_image(image, image_size), (2, 0, 1))).unsqueeze(0)
            detector_value = float(detector_cache[image_key(image_path)])
            detector_tensor = torch.tensor(
                [[(detector_value - detector_mean) / max(detector_std, 1e-6)]],
                dtype=torch.float32,
                device=device,
            )
            # (Dentro do loop for image_path in image_paths)
            raw_output = model(tensor.to(device), detector_tensor)
            
            if len(raw_output.shape) == 4:
                # NOVO: Zero-Thresholding. Ignora ruído térmico abaixo de 0.05
                cleaned_output = torch.where(raw_output < 0.05, torch.zeros_like(raw_output), raw_output)
                output = torch.sum(cleaned_output).item()
                
                # Extrair o mapa limpo para guardares
                pred_map = cleaned_output.squeeze().cpu().numpy()
            else:
                output = raw_output.squeeze().item() * target_std + target_mean
                # (o resto do código fica igual)
                
            output = float(clamp_counts(np.array([output], dtype=np.float32))[0])
            predictions.append(int(round(output)))
            # (Dentro do loop for image_path in image_paths da função predict_images):
            raw_output = model(tensor.to(device), detector_tensor)

            # Extrair a matriz 256x256 da previsão
            pred_map = raw_output.squeeze().cpu().numpy()

            # Guardar como imagem térmica para tu veres!
            os.makedirs("output/heatmaps", exist_ok=True)
            plt.imshow(pred_map, cmap='jet') # O 'jet' faz os picos ficarem vermelhos e o fundo azul
            plt.colorbar()
            plt.title(f"Bolas estimadas: {torch.sum(raw_output).item():.1f}")
            plt.savefig(f"output/heatmaps/heatmap_{image_path.stem}.png")
            plt.close()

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
        float(checkpoint.get("detector_mean", 0.0)),
        float(checkpoint.get("detector_std", 1.0)),
        Path(args.task1_cache),
        Path(args.task1_debug_dir),
        args.refresh_task1_cache,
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
    parser.add_argument("--task1-cache", default=str(DEFAULT_TASK1_CACHE), help="JSON cache for Task 1 detector counts.")
    parser.add_argument("--task1-debug-dir", default=str(DEFAULT_TASK1_DEBUG_DIR), help="Debug folder used while caching Task 1 detector counts.")
    parser.add_argument("--refresh-task1-cache", action="store_true", help="Recompute cached Task 1 detector counts.")

    subparsers = parser.add_subparsers(dest="command")

    train_parser = subparsers.add_parser("train", help="Train one architecture and save a checkpoint.")
    train_parser.add_argument("--coco-json", default="new/_annotations.coco.json")
    train_parser.add_argument("--images-dir", default="development_set")
    train_parser.add_argument("--architecture", choices=sorted(MODEL_FACTORIES), default="hybrid_cnn")
    train_parser.add_argument("--output", default="output/task2/hybrid_cnn_ball_count.pt")
    train_parser.add_argument("--image-size", type=int, default=160)
    train_parser.add_argument("--batch-size", type=int, default=16)
    train_parser.add_argument("--epochs", type=int, default=30)
    train_parser.add_argument("--learning-rate", type=float, default=1e-3)
    train_parser.add_argument("--val-ratio", type=float, default=0.2)
    train_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    train_parser.add_argument("--use-task1-counts", action="store_true", default=True, help="Use cached Task 1 detector counts as an extra feature.")
    train_parser.add_argument("--patience", type=int, default=15, help="Épocas a esperar antes do Early Stopping")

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
    eval_parser.add_argument("--use-task1-counts", action="store_true", default=True, help="Use cached Task 1 detector counts as an extra feature.")

    predict_parser = subparsers.add_parser("predict", help="Run inference from an input JSON list.")
    predict_parser.add_argument("--model", default="output/task2/hybrid_cnn_ball_count.pt")
    predict_parser.add_argument("--input-json", default="example_json/input.json")
    predict_parser.add_argument("--output-json", default="output/output_task2.json")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not args.command:
        args.command = "predict"
        args.model = "output/task2/hybrid_cnn_ball_count.pt"
        args.input_json = "example_json/input.json"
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
