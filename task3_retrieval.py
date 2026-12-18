from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.spatial.distance import cosine
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from task3_utils import canonical_table_id, load_bgr_image


SEED = 42
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
ROOT = Path(__file__).resolve().parent
TRAIN_DIR = ROOT / "datasets" / "yolo_unified" / "train" / "images"
VALID_DIR = ROOT / "datasets" / "yolo_unified" / "valid" / "images"
MODEL_PATH = ROOT / "output" / "task3_contrastive" / "best_contrastive_encoder.pth"
OUTPUT_DIR = ROOT / "eval_output" / "task3_retrieval_contrastive"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def set_seed(seed: int = SEED) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def get_all_images(folder_path: Path) -> list[Path]:
    return sorted(path for path in folder_path.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)


class ContrastiveResNet(nn.Module):
    def __init__(self, projection_dim: int = 128) -> None:
        super().__init__()
        base_resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.encoder = nn.Sequential(*list(base_resnet.children())[:-1])
        self.projector = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, projection_dim),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(x).squeeze(-1).squeeze(-1)
        projection = self.projector(features)
        return features, F.normalize(projection, dim=1)


class ContrastivePoolDataset(Dataset):
    def __init__(self, folder_path: Path) -> None:
        self.image_paths = get_all_images(folder_path)
        self.transform_a = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.transform_b = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.RandomPerspective(distortion_scale=0.5, p=1.0),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = Image.open(self.image_paths[index]).convert("RGB")
        return self.transform_a(image), self.transform_b(image)


class InfoNCELoss(nn.Module):
    def __init__(self, temperature: float = 0.1) -> None:
        super().__init__()
        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        batch_size = z_i.shape[0]
        embeddings = torch.cat([z_i, z_j], dim=0)
        similarity = torch.mm(embeddings, embeddings.t()) / self.temperature
        mask = torch.eye(2 * batch_size, device=embeddings.device, dtype=torch.bool)
        similarity = similarity.masked_fill(mask, -9e15)
        labels = torch.cat(
            [torch.arange(batch_size, 2 * batch_size), torch.arange(batch_size)],
            dim=0,
        ).to(embeddings.device)
        return self.criterion(similarity, labels)


def build_eval_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def build_contrastive_database(
    model: ContrastiveResNet,
    train_folder: Path,
) -> tuple[list[dict[str, object]], transforms.Compose]:
    model.eval()
    train_images = get_all_images(train_folder)
    eval_transform = build_eval_transform()
    database: list[dict[str, object]] = []
    print(f"[retrieval] indexing {len(train_images)} training images")

    with torch.no_grad():
        for image_path in train_images:
            image = Image.open(image_path).convert("RGB")
            tensor = eval_transform(image).unsqueeze(0).to(DEVICE)
            features, _ = model(tensor)
            database.append(
                {
                    "path": image_path,
                    "embedding": features.cpu().numpy().flatten(),
                }
            )

    return database, eval_transform


def resize_to_height(image: np.ndarray, height: int) -> np.ndarray:
    width = int(image.shape[1] * (height / image.shape[0]))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def render_topk_strip(
    query_name: str,
    query_path: Path,
    matches: list[tuple[str, float]],
    gallery_cache: dict[str, Path],
    output_path: Path,
) -> None:
    panels = []
    query_panel = resize_to_height(load_bgr_image(query_path), 260)
    cv2.rectangle(query_panel, (0, 0), (query_panel.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(query_panel, f"QUERY {query_name}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    panels.append(query_panel)

    for rank, (match_name, distance) in enumerate(matches, start=1):
        match_panel = resize_to_height(load_bgr_image(gallery_cache[match_name]), 260)
        cv2.rectangle(match_panel, (0, 0), (match_panel.shape[1], 50), (0, 0, 0), -1)
        cv2.putText(match_panel, f"TOP {rank}: {match_name}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.putText(
            match_panel,
            f"dist={distance:.3f} id={canonical_table_id(match_name)}",
            (8, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
        panels.append(match_panel)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), np.hstack(panels))


def save_pair_visualization(query_path: Path, match_path: Path, distance: float, output_path: Path) -> None:
    query_image = cv2.imread(str(query_path))
    match_image = cv2.imread(str(match_path))
    height = 400
    query_panel = resize_to_height(query_image, height)
    match_panel = resize_to_height(match_image, height)
    combined = np.hstack((query_panel, match_panel))

    cv2.rectangle(combined, (0, 0), (combined.shape[1], 45), (0, 0, 0), -1)
    cv2.putText(combined, "QUERY", (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(
        combined,
        f"BEST MATCH | dist={distance:.3f}",
        (query_panel.shape[1] + 10, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), combined)


def train_if_needed(model: ContrastiveResNet, epochs: int) -> None:
    if MODEL_PATH.exists():
        print(f"[model] loading existing encoder from {MODEL_PATH}")
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        return

    dataset = ContrastivePoolDataset(TRAIN_DIR)
    if not dataset:
        raise ValueError(f"No training images found in {TRAIN_DIR}")

    print(f"[train] training contrastive encoder for {epochs} epochs")
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0, drop_last=True)
    criterion = InfoNCELoss(temperature=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=1e-4)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for view_a, view_b in dataloader:
            view_a = view_a.to(DEVICE)
            view_b = view_b.to(DEVICE)
            optimizer.zero_grad()
            _, z_a = model(view_a)
            _, z_b = model(view_b)
            loss = criterion(z_a, z_b)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        mean_loss = total_loss / max(1, len(dataloader))
        print(f"[train] epoch {epoch + 1}/{epochs} loss={mean_loss:.4f}")

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"[train] saved encoder to {MODEL_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Contrastive retrieval baseline for Task 3.")
    parser.add_argument("--train", action="store_true", help="Force contrastive training before retrieval.")
    parser.add_argument("--epochs", type=int, default=15, help="Number of contrastive training epochs.")
    args = parser.parse_args()

    set_seed()
    model = ContrastiveResNet().to(DEVICE)
    if args.train or not MODEL_PATH.exists():
        train_if_needed(model, args.epochs)
    else:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        print(f"[model] loading existing encoder from {MODEL_PATH}")

    database, eval_transform = build_contrastive_database(model, TRAIN_DIR)
    test_images = get_all_images(VALID_DIR)
    print(f"[retrieval] running {len(test_images)} validation queries")

    for query_path in test_images:
        image = Image.open(query_path).convert("RGB")
        tensor = eval_transform(image).unsqueeze(0).to(DEVICE)
        model.eval()
        with torch.no_grad():
            query_features, _ = model(tensor)
        query_embedding = query_features.cpu().numpy().flatten()

        best_match_path: Path | None = None
        best_distance = float("inf")
        for item in database:
            candidate_distance = cosine(query_embedding, item["embedding"])
            if candidate_distance < best_distance:
                best_distance = candidate_distance
                best_match_path = Path(item["path"])

        if best_match_path is None:
            continue

        print(f"[retrieval] {query_path.name} -> {best_match_path.name} | dist={best_distance:.4f}")
        save_pair_visualization(
            query_path,
            best_match_path,
            best_distance,
            OUTPUT_DIR / f"contrastive_match_{query_path.name}",
        )

    print(f"[done] qualitative outputs written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
