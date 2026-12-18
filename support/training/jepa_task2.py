import json
import os

import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from jepa_model import IJepaBase


class JepaCounter(nn.Module):
    def __init__(self, jepa_weights_path, img_size=224, patch_size=16, embed_dim=192):
        super().__init__()

        base_model = IJepaBase(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)
        base_model.load_state_dict(torch.load(jepa_weights_path, map_location="cpu", weights_only=True))

        self.patch_embed = base_model.patch_embed
        self.pos_embed = base_model.pos_embed
        self.context_encoder = base_model.context_encoder

        for param in self.parameters():
            param.requires_grad = False

        self.regressor = nn.Sequential(nn.Linear(embed_dim, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        patches = self.patch_embed(x) + self.pos_embed
        encoded = self.context_encoder(patches)
        global_repr = encoded.mean(dim=1)
        count = self.regressor(global_repr)
        return count


class CocoCountDataset(Dataset):
    def __init__(self, img_dir, coco_json, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        import glob

        with open(coco_json, "r", encoding="utf-8") as f:
            data = json.load(f)

        img_dict = {img["id"]: img["file_name"] for img in data["images"]}

        counts = {}
        for ann in data["annotations"]:
            img_id = ann["image_id"]
            counts[img_id] = counts.get(img_id, 0) + 1

        self.samples = []
        for img_id, filename in img_dict.items():
            path = os.path.join(img_dir, filename)

            if not os.path.exists(path):
                stem = filename.split(".rf")[0].replace("_png", "").split(".")[0]
                matches = glob.glob(os.path.join(img_dir, f"{stem}*"))
                if matches:
                    path = matches[0]

            if os.path.exists(path):
                self.samples.append({"path": path, "count": counts.get(img_id, 0)})

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample["path"]).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor([sample["count"]], dtype=torch.float32)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training regression head on device: {device}")

    img_dir = "development_set"
    coco_json = "new/_annotations.coco.json"
    jepa_weights = "output/jepa/jepa_encoder_weights.pth"

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    dataset = CocoCountDataset(img_dir, coco_json, transform)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)
    print(f"Loaded {len(dataset)} images.")

    model = JepaCounter(jepa_weights).to(device)
    loss_fn = nn.SmoothL1Loss()
    optimizer = optim.Adam(model.regressor.parameters(), lr=1e-3)

    epochs = 30
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_mae = 0.0

        for images, counts in dataloader:
            images, counts = images.to(device), counts.to(device)

            optimizer.zero_grad()
            predictions = model(images)
            loss = loss_fn(predictions, counts)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_mae += torch.abs(predictions - counts).mean().item()

        avg_loss = total_loss / len(dataloader)
        avg_mae = total_mae / len(dataloader)
        print(f"Epoch [{epoch + 1}/{epochs}] | Loss: {avg_loss:.4f} | MAE: {avg_mae:.2f} balls")


if __name__ == "__main__":
    main()
