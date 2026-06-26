from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.spatial.distance import cosine
from torchvision import models, transforms


SEED = 42
ROOT = Path(__file__).resolve().parents[2]
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODEL_PATH = ROOT / "output" / "task3_contrastive" / "best_contrastive_encoder_real_topview.pth"
TRAIN_DIR = ROOT / "datasets" / "yolo_unified" / "train" / "images"
VALID_DIR = ROOT / "datasets" / "yolo_unified" / "valid" / "images"
OUTPUT_DIR = ROOT / "eval_output" / "task3_behavior_lab"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def get_all_images(folder_path: Path) -> list[Path]:
    return sorted(path for path in folder_path.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)


class ContrastiveResNet(nn.Module):
    def __init__(self, projection_dim: int = 128) -> None:
        super().__init__()
        base_resnet = models.resnet18(weights=None)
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


EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

ARTIFICIAL_TOPDOWN_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.RandomPerspective(distortion_scale=0.6, p=1.0),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

VISUAL_TOPDOWN_TRANSFORM = transforms.RandomPerspective(distortion_scale=0.6, p=1.0)


def main() -> None:
    print("Task 3 behavior lab: top-down queries vs normal views")
    if not MODEL_PATH.exists():
        print(f"Missing encoder weights: {MODEL_PATH}")
        return

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    model = ContrastiveResNet().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    print(f"[model] loaded {MODEL_PATH}")

    train_images = get_all_images(TRAIN_DIR)
    database: list[dict[str, object]] = []
    print(f"[retrieval] indexing {len(train_images)} normal-view images")
    with torch.no_grad():
        for image_path in train_images:
            image = Image.open(image_path).convert("RGB")
            tensor = EVAL_TRANSFORM(image).unsqueeze(0).to(DEVICE)
            features, _ = model(tensor)
            database.append({"path": image_path, "embedding": features.cpu().numpy().flatten()})

    query_images = get_all_images(VALID_DIR)
    sample_queries = random.sample(query_images, min(10, len(query_images)))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[retrieval] running {len(sample_queries)} artificial top-down queries")

    for index, query_path in enumerate(sample_queries):
        query_image = Image.open(query_path).convert("RGB")
        query_seed = SEED + index

        torch.manual_seed(query_seed)
        tensor_query = ARTIFICIAL_TOPDOWN_TRANSFORM(query_image).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            query_features, _ = model(tensor_query)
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

        torch.manual_seed(query_seed)
        query_visual = cv2.cvtColor(np.array(VISUAL_TOPDOWN_TRANSFORM(query_image)), cv2.COLOR_RGB2BGR)
        match_visual = cv2.imread(str(best_match_path))
        height = 400
        query_resized = cv2.resize(
            query_visual,
            (int(query_visual.shape[1] * (height / query_visual.shape[0])), height),
        )
        match_resized = cv2.resize(
            match_visual,
            (int(match_visual.shape[1] * (height / match_visual.shape[0])), height),
        )
        combined = np.hstack((query_resized, match_resized))

        cv2.rectangle(combined, (0, 0), (combined.shape[1], 45), (0, 0, 0), -1)
        cv2.putText(combined, "QUERY (synthetic top-down)", (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(
            combined,
            f"MATCH (normal view) | dist={best_distance:.3f}",
            (query_resized.shape[1] + 10, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.imwrite(str(OUTPUT_DIR / f"behavior_{query_path.name}"), combined)

    print(f"[done] outputs written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
