import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader

def main():
    # 1. Configurar o Modelo (ResNet18 pré-treinada)
    # Este modelo já sabe ver formas e texturas, só temos de o adaptar para 16 bolas
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 16) # 16 classes (0 a 15)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # 2. Dataset
    # Deves ter uma pasta 'balls_data' com subpastas '0', '1', ..., '15'
    # Podes gerar isto correndo um script que recorta as bolas usando o teu YOLO
    train_dir = "balls_data" 
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    train_ds = datasets.ImageFolder(train_dir, transform=transform)
    loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    
    # 3. Treino
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    model.train()
    for epoch in range(10): # Fine-tuning é rápido!
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1} concluída.")

    torch.save(model.state_dict(), "output/ball_classifier_best.pth")

if __name__ == "__main__":
    main()