import os

import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from jepa_model import IJepaBase, update_target_encoder_ema


class PoolTableDataset(Dataset):
    """Read all images from a directory for self-supervised training."""

    def __init__(self, img_dir, transform=None):
        super().__init__()
        self.img_dir = img_dir
        self.transform = transform
        self.img_paths = []
        valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

        for file in os.listdir(img_dir):
            if os.path.splitext(file)[1].lower() in valid_extensions:
                self.img_paths.append(os.path.join(img_dir, file))

        if len(self.img_paths) == 0:
            print(f"Warning: no images found in {img_dir}")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    img_dir = "development_set"
    batch_size = 8
    epochs = 50
    lr = 1e-4
    ema_momentum = 0.996

    img_size = 224
    patch_size = 16
    embed_dim = 192

    transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    dataset = PoolTableDataset(img_dir=img_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    print(f"Loaded {len(dataset)} images.")

    model = IJepaBase(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)
    model = model.to(device)

    loss_fn = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.04)

    print("Starting training.")
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for batch_idx, images in enumerate(dataloader):
            images = images.to(device)

            optimizer.zero_grad()
            predicted_targets, targets_true = model(images)
            loss = loss_fn(predicted_targets, targets_true)
            loss.backward()
            optimizer.step()

            update_target_encoder_ema(model.context_encoder, model.target_encoder, momentum=ema_momentum)
            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch + 1}/{epochs}] | Mean loss: {avg_loss:.4f}")

    os.makedirs("output/jepa", exist_ok=True)
    torch.save(model.state_dict(), "output/jepa/jepa_encoder_weights.pth")
    print("Training finished. Weights saved to 'output/jepa/jepa_encoder_weights.pth'.")


if __name__ == "__main__":
    main()
