import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import json

# Importar o modelo base
from jepa_model import IJepaBase

# 1. O Novo Modelo para Contar Bolas
class JepaCounter(nn.Module):
    def __init__(self, jepa_weights_path, img_size=224, patch_size=16, embed_dim=192):
        super().__init__()
        
        # Carregar a base do JEPA
        base_model = IJepaBase(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)
        base_model.load_state_dict(torch.load(jepa_weights_path, map_location="cpu", weights_only=True))
        
        # Queremos apenas o extrator de patches e o Context Encoder
        self.patch_embed = base_model.patch_embed
        self.pos_embed = base_model.pos_embed
        self.context_encoder = base_model.context_encoder
        
        # Congelar os pesos do JEPA (não queremos estragar o que ele já aprendeu!)
        for param in self.parameters():
            param.requires_grad = False
            
        # Adicionar a Cabeça de Regressão (Regression Head)
        # Transforma o vetor de tamanho 'embed_dim' num único número (contagem)
        self.regressor = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
    def forward(self, x):
        # Passar a imagem pelo extrator
        patches = self.patch_embed(x) + self.pos_embed
        
        # Passar pelo Context Encoder (sem esconder nenhum patch desta vez!)
        encoded = self.context_encoder(patches)
        
        # Fazer a média de todos os patches (Global Average Pooling) para ter 1 vetor por imagem
        global_repr = encoded.mean(dim=1)
        
        # Prever o número de bolas
        count = self.regressor(global_repr)
        return count

# 2. Dataset Customizado que lê o JSON do COCO para saber os "targets" reais
class CocoCountDataset(Dataset):
    def __init__(self, img_dir, coco_json, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        import glob
        
        # Ler o JSON
        with open(coco_json, 'r') as f:
            data = json.load(f)
            
        # Mapear image_id para nome do ficheiro
        img_dict = {img['id']: img['file_name'] for img in data['images']}
        
        # Contar bolas (nas anotações de bolas válidas)
        counts = {}
        for ann in data['annotations']:
            # Vamos contar apenas categorias de bolas e não marcas na mesa (se houver)
            img_id = ann['image_id']
            counts[img_id] = counts.get(img_id, 0) + 1
            
        # Construir lista final com procura tolerante a nomes do Roboflow
        self.samples = []
        for img_id, filename in img_dict.items():
            path = os.path.join(img_dir, filename)
            
            # Se não encontrar o ficheiro exato, procura por ficheiros que comecem pelo mesmo prefixo
            if not os.path.exists(path):
                # Limpa a parte do ".rf" que o Roboflow adiciona
                stem = filename.split(".rf")[0].replace("_png", "").split(".")[0]
                matches = glob.glob(os.path.join(img_dir, f"{stem}*"))
                if matches:
                    path = matches[0] # Fica com a primeira correspondência
                    
            if os.path.exists(path):
                self.samples.append({
                    'path': path,
                    'count': counts.get(img_id, 0) # Se não tiver anotações, tem 0 bolas
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample['path']).convert("RGB")
        
        if self.transform:
            image = self.transform(image)
            
        # Retorna a imagem e o valor real em formato float
        return image, torch.tensor([sample['count']], dtype=torch.float32)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"A iniciar treino da Cabeça de Regressão no dispositivo: {device}")
    
    # Caminhos
    img_dir = "development_set"
    coco_json = "new/_annotations.coco.json"
    jepa_weights = "output/jepa/jepa_encoder_weights.pth"
    
    # Preparações
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = CocoCountDataset(img_dir, coco_json, transform)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)
    print(f"Total de imagens carregadas para contagem: {len(dataset)}")
    
    # Criar modelo
    model = JepaCounter(jepa_weights).to(device)
    
    # Como queremos prever um número contínuo, usamos Mean Absolute Error (L1Loss) ou SmoothL1Loss
    loss_fn = nn.SmoothL1Loss()
    
    # Otimizador apenas para a camada de regressão!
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
            # Calcular o Erro Absoluto Médio (MAE) para ter uma métrica humana (ex: errar por 2 bolas)
            total_mae += torch.abs(predictions - counts).mean().item()
            
        avg_loss = total_loss / len(dataloader)
        avg_mae = total_mae / len(dataloader)
        print(f"Epoch [{epoch+1}/{epochs}] | Loss: {avg_loss:.4f} | Erro Médio (MAE): {avg_mae:.2f} bolas")

if __name__ == "__main__":
    main()