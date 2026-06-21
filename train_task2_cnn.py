import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

class YoloUnifiedCountDataset(Dataset):
    def __init__(self, base_dir, split='train', transform=None):
        self.transform = transform
        self.samples = []
        
        img_dir = os.path.join(base_dir, split, 'images')
        lbl_dir = os.path.join(base_dir, split, 'labels')
        
        if not os.path.exists(img_dir):
            raise FileNotFoundError(f"Caminho não encontrado: {img_dir}")
            
        print(f"[{split.upper()}] A carregar imagens do dataset unificado...")
        for filename in os.listdir(img_dir):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(img_dir, filename)
                
                # Encontrar o ficheiro de texto do YOLO correspondente
                name, _ = os.path.splitext(filename)
                lbl_path = os.path.join(lbl_dir, name + '.txt')
                
                count = 0.0
                if os.path.exists(lbl_path):
                    with open(lbl_path, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                w = float(parts[3])
                                h = float(parts[4])
                                # Filtro anti-lixo: Se a caixa for menor que 1.5% do ecrã, é um diamante/sombra! Ignorar.
                                if w > 0.015 and h > 0.015:
                                    count += 1.0
                        
                self.samples.append({"path": img_path, "count": count})
                
        print(f"[{split.upper()}] Sucesso! {len(self.samples)} imagens carregadas e convertidas para contagem.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        image = Image.open(item["path"]).convert("RGB")
        count = torch.tensor([item["count"]], dtype=torch.float32)
        
        if self.transform:
            image = self.transform(image)
            
        return image, count

def main():
    print("==================================================")
    # Definir o caminho para a tua pasta unificada do YOLO
    base_dataset_dir = "datasets/yolo_unified"
    
    batch_size = 32
    num_epochs = 30
    learning_rate = 0.0005
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Hardware ativo para o treino: {device}")
    print("==================================================\n")

    # Data Augmentation robusto para a mesa inteira
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_dataset = YoloUnifiedCountDataset(base_dataset_dir, split='train', transform=train_transforms)
    val_dataset = YoloUnifiedCountDataset(base_dataset_dir, split='valid', transform=val_transforms)

    dataloaders = {
        'train': DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4),
        'val': DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    }

    # Carregar a CNN ResNet18
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 1) # Saída de regressão linear (1 neurónio)
    model = model.to(device)

    criterion = nn.L1Loss() # Otimiza diretamente o MAE
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    best_mae = float('inf')
    
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0

            for inputs, counts in dataloaders[phase]:
                inputs = inputs.to(device)
                counts = counts.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    loss = criterion(outputs, counts)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)

            if phase == 'train':
                scheduler.step()

            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            print(f'{phase.capitalize()} MAE: {epoch_loss:.4f}')

            if phase == 'val' and epoch_loss < best_mae:
                best_mae = epoch_loss
                os.makedirs('output/task2_cnn', exist_ok=True)
                torch.save(model.state_dict(), 'output/task2_cnn/best_count_regressor.pth')

    print(f'\nTreino concluído! Melhor MAE de Validação: {best_mae:.4f} bolas.')

if __name__ == '__main__':
    main()