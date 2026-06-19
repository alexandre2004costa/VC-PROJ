import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import glob

# Importar o nosso modelo e a função EMA do ficheiro anterior
from jepa_model import IJepaBase, update_target_encoder_ema

class PoolTableDataset(Dataset):
    """
    Dataset simples que lê todas as imagens de uma pasta.
    Não precisamos de labels para o treino self-supervised!
    """
    def __init__(self, img_dir, transform=None):
        super().__init__()
        self.img_dir = img_dir
        self.transform = transform
        # Procurar ficheiros de imagem (podes adicionar mais extensões se necessário)
        self.img_paths = []
        valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        
        for file in os.listdir(img_dir):
            if os.path.splitext(file)[1].lower() in valid_extensions:
                self.img_paths.append(os.path.join(img_dir, file))
                         
        if len(self.img_paths) == 0:
            print(f"AVISO: Nenhuma imagem encontrada em {img_dir}!")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        image = Image.open(img_path).convert("RGB")
        
        if self.transform:
            image = self.transform(image)
            
        return image

def main():
    # 1. Configurações e Hiperparâmetros
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"A treinar no dispositivo: {device}")
    
    img_dir = "development_set" # A pasta onde tens as imagens (ou "new", se preferires)
    batch_size = 8           # Ajusta consoante a memória da tua placa gráfica (VRAM)
    epochs = 50              # Número de vezes que vai ver o dataset todo
    lr = 1e-4                # Taxa de aprendizagem (Learning Rate)
    ema_momentum = 0.996     # Momentum para o professor (Target Encoder)
    
    # Parâmetros da arquitetura (devem coincidir com os do teu ficheiro jepa_model)
    img_size = 224
    patch_size = 16
    embed_dim = 192          # Lembra-te que usamos 192 para ser divisível por 12 cabeças de atenção
    
    # 2. Preparações de Dados (Data Augmentation básico e redimensionamento)
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2), # Ajuda o modelo a ser mais robusto
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],  # Normalização standard do PyTorch
                             std=[0.229, 0.224, 0.225])
    ])
    
    dataset = PoolTableDataset(img_dir=img_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    
    print(f"Total de imagens carregadas: {len(dataset)}")
    
    # 3. Inicializar Modelo, Loss e Otimizador
    model = IJepaBase(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)
    model = model.to(device)
    
    # Usamos Mean Squared Error porque estamos a comparar os vetores numéricos de representação
    loss_fn = nn.MSELoss()
    
    # O AdamW é o standard moderno para treinar Transformers
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.04)
    
    # 4. O Ciclo de Treino (Training Loop)
    print("A iniciar o treino...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        
        for batch_idx, images in enumerate(dataloader):
            images = images.to(device)
            
            # Limpar gradientes antigos
            optimizer.zero_grad()
            
            # Forward pass: gerar previsões e obter os alvos reais do "professor"
            predicted_targets, targets_true = model(images)
            
            # Calcular o erro
            loss = loss_fn(predicted_targets, targets_true)
            
            # Backward pass: calcular gradientes
            loss.backward()
            
            # Atualizar os pesos do Context Encoder e do Predictor
            optimizer.step()
            
            # ATUALIZAÇÃO MÁGICA DO JEPA: Atualizar o Target Encoder via EMA
            update_target_encoder_ema(model.context_encoder, model.target_encoder, momentum=ema_momentum)
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{epochs}] | Loss Média: {avg_loss:.4f}")
        
    # 5. Guardar o modelo no fim
    os.makedirs("output/jepa", exist_ok=True)
    torch.save(model.state_dict(), "output/jepa/jepa_encoder_weights.pth")
    print("Treino concluído! Pesos guardados em 'output/jepa/jepa_encoder_weights.pth'.")

if __name__ == "__main__":
    main()