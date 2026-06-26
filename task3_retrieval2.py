import os
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cosine
import random

# Definir a semente para reprodutibilidade
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ==========================================
# 1. ARQUITETURA SIMCLR (CONTRASTIVE LEARNING)
# ==========================================
class ContrastiveResNet(nn.Module):
    def __init__(self, projection_dim=128):
        super().__init__()
        base_resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # Cortamos a última camada para obter o extrator de características de 512D
        self.encoder = nn.Sequential(*list(base_resnet.children())[:-1])
        
        # Cabeça de Projeção (Projection Head) MLP - Essencial para Contrastive Learning
        self.projector = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, projection_dim)
        )

    def forward(self, x):
        # Extrair features de alta dimensão
        h = self.encoder(x).squeeze(-1).squeeze(-1)
        # Projetar para o espaço contrastivo (apenas usado no treino)
        z = self.projector(h)
        return h, F.normalize(z, dim=1)

# ==========================================
# 2. DATASET CONTRASTIVO (PARES POSITIVOS REAIS TASK 1)
# ==========================================
class ContrastivePoolDataset(Dataset):
    def __init__(self, folder_path, top_views_folder="output/top_views"):
        extensions = ('*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG')
        self.img_paths = []
        for ext in extensions:
            self.img_paths.extend(list(Path(folder_path).glob(ext)))
            
        self.top_views_dir = Path(top_views_folder)
            
        # Transformação A: Focada na Imagem Original (Adiciona ruído de cor para a rede não decorar a iluminação)
        self.transform_a = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Transformação B: Apenas formata a imagem Vista de Cima da Task 1 para a rede ler
        self.transform_b = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Fallback (Plano B): Se a Task 1 não conseguiu gerar a vista de cima de uma imagem específica
        self.fallback_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomPerspective(distortion_scale=0.5, p=1.0),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        img_orig = Image.open(img_path).convert('RGB')
        
        # Gera a Visão A (Original c/ ruído)
        view_a = self.transform_a(img_orig)
        
        # Procura a Vista de Cima real gerada pela Task 1
        # (Assume que o ficheiro tem o mesmo nome, ex: output/top_views/imagem1.png)
        top_view_path = self.top_views_dir / img_path.name
        
        if top_view_path.exists():
            img_top = Image.open(top_view_path).convert('RGB')
            view_b = self.transform_b(img_top)
        else:
            # Se a Task 1 falhou nessa imagem, usamos a homografia artificial como Plano B para o código não crashar
            view_b = self.fallback_transform(img_orig)
        
        return view_a, view_b

# ==========================================
# 3. FUNÇÃO DE PERDA INFONCE (NT-XENT LOSS)
# ==========================================
class InfoNCELoss(nn.Module):
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, z_i, z_j):
        batch_size = z_i.shape[0]
        # Juntar todas as projeções do batch
        z = torch.cat([z_i, z_j], dim=0)
        
        # Matriz de Semelhança por Cosseno entre todos os elementos
        sim_matrix = torch.mm(z, z.t()) / self.temperature
        
        # Mascarar a auto-semelhança (diagonal) para ignorar a comparação do vetor consigo mesmo
        mask = torch.eye(2 * batch_size, device=z.device).bool()
        sim_matrix = sim_matrix.masked_fill(mask, -9e15)
        
        # Alvos (Labels): O par positivo de i está na posição (i + batch_size)
        labels = torch.cat([torch.arange(batch_size, 2 * batch_size), torch.arange(batch_size)], dim=0)
        labels = labels.to(z.device)
        
        return self.criterion(sim_matrix, labels)

# ==========================================
# 4. FUNÇÕES DE INFERÊNCIA E RETRIEVAL
# ==========================================
def get_all_images(folder_path):
    extensions = ('*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG')
    files = []
    for ext in extensions:
        files.extend(Path(folder_path).glob(ext))
    return files

def build_contrastive_database(model, train_folder):
    model.eval()
    train_images = get_all_images(train_folder)
    
    # Transformação padrão sem distorções para indexação
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    database = []
    print(f"[RETRIEVAL] A extrair embeddings calibrados de {len(train_images)} imagens de treino...")
    
    with torch.no_grad():
        for img_path in train_images:
            img = Image.open(img_path).convert('RGB')
            tensor = eval_transform(img).unsqueeze(0).to(device)
            # Extraímos do encoder (512D) e não do projector, como manda o framework SimCLR
            features, _ = model(tensor)
            emb = features.cpu().numpy().flatten()
            database.append({"path": str(img_path), "embedding": emb})
            
    return database, eval_transform

# ==========================================
# 5. PIPELINE PRINCIPAL (MAIN)
# ==========================================
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Tarefa 3 Avançada: Contrastive Learning & Table Retrieval")
    parser.add_argument('--train', action='store_true', help="Executa o treino contrastivo (Pretext Task)")
    parser.add_argument('--epochs', type=int, default=15, help="Número de épocas para o treino contrastivo")
    args = parser.parse_args()

    print("==========================================================")
    print(" TAREFA 3 SUPREMA: SELF-SUPERVISED CONTRASTIVE RETRIEVAL ")
    print("==========================================================\n")
    print(f"Dispositivo de hardware ativo: {device}")

    train_folder = "datasets/yolo_unified/train/images"
    valid_folder = "datasets/yolo_unified/valid/images"
    model_path = "output/task3_contrastive/best_contrastive_encoder.pth"

    model = ContrastiveResNet().to(device)

    # --- FASE 1: PRETEXT TASK (CONTRASTIVE LEARNING TRAIN) ---
    if args.train or not os.path.exists(model_path):
        print(f"\n--- Iniciando Tarefa de Pretexto: Treino Contrastivo ({args.epochs} Épocas) ---")
        dataset = ContrastivePoolDataset(train_folder)
        
        # Como o erro ocorreu antes, garantimos que a pasta existe. E usamos drop_last=True para o InfoNCE não falhar no final.
        if len(dataset) == 0:
            print(f"ERRO: Nenhuma imagem encontrada em {train_folder}.")
            return
            
        dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0, drop_last=True)
        
        criterion = InfoNCELoss(temperature=0.1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=1e-4)
        
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        for epoch in range(args.epochs):
            model.train()
            total_loss = 0.0
            for view_a, view_b in dataloader:
                view_a, view_b = view_a.to(device), view_b.to(device)
                
                optimizer.zero_grad()
                
                _, z_a = model(view_a)
                _, z_b = model(view_b)
                
                loss = criterion(z_a, z_b)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                
            print(f"Época [{epoch+1}/{args.epochs}] | InfoNCE Loss Médio: {total_loss / len(dataloader):.4f}")
            
        torch.save(model.state_dict(), model_path)
        print(f"Pretext Task concluída! Modelo contrastivo gravado em: {model_path}")
    else:
        print(f"\n[INFO] A carregar pesos calibrados do Self-Supervised Encoder pré-existente.")
        model.load_state_dict(torch.load(model_path, map_location=device))

    # --- FASE 2: INDEXAÇÃO DA BASE DE DADOS (DOWNSTREAM SPLIT) ---
    database, eval_transform = build_contrastive_database(model, train_folder)
    
    # --- FASE 3: RETRIEVAL QUALITATIVO (ACEITANDO FRAMES ADJACENTES COMO PEDE O GUIÃO) ---
    test_images = get_all_images(valid_folder)
    print(f"\n[RETRIEVAL] Encontradas {len(test_images)} imagens de teste para Procura Semântica.")
    
    output_dir = "eval_output/task3_retrieval_contrastive"
    os.makedirs(output_dir, exist_ok=True)
    
    # Escolher 5 imagens para avaliação qualitativa
    sample_tests = test_images

    print("\nA executar a Procura por Vizinhos Mais Próximos no Espaço Latente...")
    for query_path in sample_tests:
        img_pil = Image.open(query_path).convert('RGB')
        tensor = eval_transform(img_pil).unsqueeze(0).to(device)
        
        model.eval()
        with torch.no_grad():
            query_features, _ = model(tensor)
        query_emb = query_features.cpu().numpy().flatten()
        
        best_match_path = None
        min_dist = float('inf')
        
        # Varredura completa da base de treino
        for item in database:
            dist = cosine(query_emb, item["embedding"])
            if dist < min_dist:
                min_dist = dist
                best_match_path = item["path"]
                
        print(f"Query: {query_path.name} -> Match Perfeito Treino: {Path(best_match_path).name} | Distância Cosseno: {min_dist:.4f}")
        
        # Construir visualização lado-a-lado qualitativa para o professor
        img_query = cv2.imread(str(query_path))
        img_match = cv2.imread(best_match_path)
        
        h = 400
        w1 = int(img_query.shape[1] * (h / img_query.shape[0]))
        w2 = int(img_match.shape[1] * (h / img_match.shape[0]))
        
        combined = np.hstack((cv2.resize(img_query, (w1, h)), cv2.resize(img_match, (w2, h))))
        
        # Barra de Anotação Superior
        cv2.rectangle(combined, (0, 0), (combined.shape[1], 45), (0, 0, 0), -1)
        cv2.putText(combined, f"TESTE (Query)", (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(combined, f"VIZINHO MAIS PROXIMO (Treino) | Dist: {min_dist:.3f}", (w1 + 10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        out_filename = f"contrastive_match_{query_path.name}"
        cv2.imwrite(os.path.join(output_dir, out_filename), combined)
        
    print(f"\nAvaliação Qualitativa concluída! Gráficos gravados na pasta: {output_dir}/")

if __name__ == "__main__":
    main()