import os
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cosine

# ==========================================
# 1. CARREGAR OS MODELOS GLOBAIS
# ==========================================
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print("A carregar CNN (ResNet18) como Extrator de Features Visuais...")
resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
feature_extractor = feature_extractor.to(device)
feature_extractor.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ==========================================
# 2. FUNÇÕES AUXILIARES
# ==========================================
def get_image_embedding(img_path):
    img = Image.open(img_path).convert('RGB')
    tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        features = feature_extractor(tensor)
    return features.cpu().numpy().flatten()

def get_all_images(folder_path):
    extensions = ('*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG')
    files = []
    for ext in extensions:
        files.extend(Path(folder_path).glob(ext))
    return files

def get_video_source(filename):
    """ Extrai o prefixo (ex: 'ext1', 'princ') para evitar a Batota (Data Leakage) """
    return filename.split('_')[0]

# ==========================================
# 3. CONSTRUÇÃO DA BASE DE DADOS
# ==========================================
def build_training_database():
    train_dir = Path("datasets/yolo_unified/train/images")
    train_images = get_all_images(train_dir)
    
    db = []
    if not train_images:
        return db
        
    print(f"A extrair impressões digitais de {len(train_images)} imagens de treino...")
    for img_path in train_images:
        emb = get_image_embedding(img_path)
        db.append({"path": str(img_path), "embedding": emb})
    return db

# ==========================================
# 4. LÓGICA PRINCIPAL DE RETRIEVAL
# ==========================================
def main():
    print("==================================================")
    print(" TAREFA 3: DEEP VISUAL TABLE RETRIEVAL (ResNet18) ")
    print("==================================================\n")
    
    database = build_training_database()
    if not database:
        print("ERRO: A base de dados de treino está vazia. Verifica os caminhos!")
        return
        
    valid_dir = Path("datasets/yolo_unified/valid/images")
    test_images = get_all_images(valid_dir)
    print(f"Encontradas {len(test_images)} imagens de teste na pasta de validação.")
    
    os.makedirs("eval_output/task3_retrieval_deep", exist_ok=True)
    
    print("\nA procurar as mesas mais semelhantes (com filtro de diversidade de vídeo)...")
    
    import random
    random.seed(42)
    sample_tests = random.sample(test_images, min(5, len(test_images)))

    for query_img in sample_tests:
        query_emb = get_image_embedding(query_img)
        query_source = get_video_source(query_img.name)
        
        best_match_path = None
        min_dist = float('inf')
        
        for item in database:
            db_img_name = Path(item["path"]).name
            db_source = get_video_source(db_img_name)
            
            # FILTRO ANTI-BATOTA: Proíbe imagens do mesmo vídeo original!
            if query_source == db_source:
                continue 
                
            dist = cosine(query_emb, item["embedding"])
            
            if dist < min_dist:
                min_dist = dist
                best_match_path = item["path"]
                
        if best_match_path is None:
            print(f"Teste: {query_img.name} -> Nenhuma mesa alternativa encontrada.")
            continue
            
        match_source = get_video_source(Path(best_match_path).name)
        print(f"Teste ({query_source}): {query_img.name[:15]}... -> Gêmea ({match_source}): {Path(best_match_path).name[:15]}... (Distância: {min_dist:.4f})")
        
        # Gerar a imagem qualitativa
        img1 = cv2.imread(str(query_img))
        img2 = cv2.imread(best_match_path)
        
        h = 400
        w1 = int(img1.shape[1] * (h / img1.shape[0]))
        w2 = int(img2.shape[1] * (h / img2.shape[0]))
        
        combined = np.hstack((cv2.resize(img1, (w1, h)), cv2.resize(img2, (w2, h))))
        cv2.rectangle(combined, (0, 0), (combined.shape[1], 40), (0,0,0), -1)
        cv2.putText(combined, f"TESTE ({query_source})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        cv2.putText(combined, f"GÊMEA (Outro video: {match_source})", (w1 + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        
        cv2.imwrite(f"eval_output/task3_retrieval_deep/match_{query_img.name}", combined)
        
    print("\nVisualizações guardadas em: eval_output/task3_retrieval_deep/")

if __name__ == "__main__":
    main()