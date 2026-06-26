import os
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cosine
import random

# ==========================================
# 1. ARQUITETURA DO MODELO (Para carregar os pesos)
# ==========================================
class ContrastiveResNet(nn.Module):
    def __init__(self, projection_dim=128):
        super().__init__()
        base_resnet = models.resnet18(weights=None)
        self.encoder = nn.Sequential(*list(base_resnet.children())[:-1])
        self.projector = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, projection_dim)
        )

    def forward(self, x):
        h = self.encoder(x).squeeze(-1).squeeze(-1)
        z = self.projector(h)
        return h, F.normalize(z, dim=1)

# ==========================================
# 2. CONFIGURAÇÕES E TRANSFORMAÇÕES
# ==========================================
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Transformação Padrão (Como as imagens normais entram na memória)
eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Transformação Artificial Extrema (Gera a Vista de Cima para as Queries)
# Usamos distortion_scale=0.6 para espalmar agressivamente a mesa
artificial_topdown_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomPerspective(distortion_scale=0.6, p=1.0),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def get_all_images(folder_path):
    extensions = ('*.png', '*.jpg', '*.jpeg')
    files = []
    for ext in extensions:
        files.extend(Path(folder_path).glob(ext))
    return files

# ==========================================
# 3. LÓGICA DO LABORATÓRIO COMPORTAMENTAL
# ==========================================
def main():
    print("==========================================================")
    print(" LABORATÓRIO COMPORTAMENTAL: TOP-DOWN VS NORMAL VIEWS ")
    print("==========================================================\n")
    
    # 1. Carregar a Rede Treinada
    model_path = "output/task3_contrastive/best_contrastive_encoder.pth"
    if not os.path.exists(model_path):
        print(f"ERRO: Ficheiro de pesos não encontrado em {model_path}")
        return
        
    model = ContrastiveResNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print("Modelo Contrastivo carregado com sucesso!")

    # 2. Construir a Memória com a grande maioria do dataset (Imagens Normais)
    train_folder = "datasets/yolo_unified/train/images"
    train_images = get_all_images(train_folder)
    database = []
    
    print(f"A ler {len(train_images)} imagens normais para a memória da rede...")
    with torch.no_grad():
        for img_path in train_images:
            img = Image.open(img_path).convert('RGB')
            tensor = eval_transform(img).unsqueeze(0).to(device)
            features, _ = model(tensor)
            database.append({"path": str(img_path), "embedding": features.cpu().numpy().flatten()})

    # 3. Gerar Queries Artificiais Top-Down com o dataset de validação
    valid_folder = "datasets/yolo_unified/valid/images"
    test_images = get_all_images(valid_folder)
    
    random.seed(42)
    sample_tests = random.sample(test_images, min(10, len(test_images)))
    
    output_dir = "eval_output/lab_comportamento"
    os.makedirs(output_dir, exist_ok=True)
    
    print("\nA usar Vistas Artificiais (Top-Down) para procurar Vistas Normais...\n")
    
    # Apenas para extrair a imagem visual da distorção gerada pelo PyTorch para nós vermos
    visual_transform = transforms.RandomPerspective(distortion_scale=0.6, p=1.0)
    
    for query_path in sample_tests:
        img_pil = Image.open(query_path).convert('RGB')
        
        # O Ponto Chave: Passar a imagem pela distorção top-down ANTES de extrair features
        tensor_query = artificial_topdown_transform(img_pil).unsqueeze(0).to(device)
        
        with torch.no_grad():
            query_features, _ = model(tensor_query)
        query_emb = query_features.cpu().numpy().flatten()
        
        # Procurar na base de dados Normal
        best_match_path = None
        min_dist = float('inf')
        
        for item in database:
            dist = cosine(query_emb, item["embedding"])
            if dist < min_dist:
                min_dist = dist
                best_match_path = item["path"]
                
        print(f"Query Top-Down: {query_path.name[:15]}... -> Match Normal: {Path(best_match_path).name[:15]}... | Dist: {min_dist:.4f}")
        
        # --- PREPARAÇÃO VISUAL ---
        # Gerar a versão visual da Query distorcida para poderes ver no ecrã
        torch.manual_seed(42) # Forçar a mesma distorção visual que a rede viu
        img_query_visual_pil = visual_transform(img_pil)
        img_query_visual = cv2.cvtColor(np.array(img_query_visual_pil), cv2.COLOR_RGB2BGR)
        
        img_match = cv2.imread(best_match_path)
        
        h = 400
        w1 = int(img_query_visual.shape[1] * (h / img_query_visual.shape[0]))
        w2 = int(img_match.shape[1] * (h / img_match.shape[0]))
        
        combined = np.hstack((cv2.resize(img_query_visual, (w1, h)), cv2.resize(img_match, (w2, h))))
        
        cv2.rectangle(combined, (0, 0), (combined.shape[1], 45), (0, 0, 0), -1)
        cv2.putText(combined, "QUERY (Gerada Top-Down)", (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(combined, f"MATCH NORMAL (Memoria) | Dist: {min_dist:.3f}", (w1 + 10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imwrite(os.path.join(output_dir, f"behavior_{query_path.name}"), combined)
        
    print(f"\nLaboratório concluído! Verifica a pasta: {output_dir}/ para veres o comportamento do modelo.")

if __name__ == "__main__":
    main()