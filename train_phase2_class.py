import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import json

def main():
    print("A preparar a Fase 2: O Inspetor de Cores (ResNet18)...")
    
    # Hiperparâmetros
    batch_size = 64
    num_epochs = 20
    learning_rate = 0.001
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"A treinar no dispositivo: {device}")

    # 1. Data Augmentation (MUITO CUIDADO: Não mudamos o Hue/Matiz, senão a bola amarela vira laranja!)
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((64, 64)), # As bolas são pequenas, 64x64 chega perfeitamente
            transforms.RandomRotation(180), # Podemos rodar a bola à vontade
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.0), # Hue = 0!
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    # 2. Carregar os Datasets
    data_dir = 'datasets/classifier_data'
    image_datasets = {
        x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])
        for x in ['train', 'val']
    }
    dataloaders = {
        x: DataLoader(image_datasets[x], batch_size=batch_size, shuffle=True, num_workers=4)
        for x in ['train', 'val']
    }
    
    class_names = image_datasets['train'].classes
    num_classes = len(class_names)
    print(f"Classes detetadas ({num_classes}): {class_names}")

    # 3. Importar o ResNet18 Pré-treinado e trocar a cabeça final
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes) # Substituir para o nosso número de classes
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # 4. O Loop de Treino
    best_acc = 0.0
    
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / len(image_datasets[phase])
            epoch_acc = running_corrects.double() / len(image_datasets[phase])

            print(f'{phase.capitalize()} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            # Guardar o melhor modelo
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                os.makedirs('output/phase2_classifier', exist_ok=True)
                torch.save(model.state_dict(), 'output/phase2_classifier/best_resnet.pth')
                
                # Vamos guardar também o mapeamento das classes para a Fase 3 não se confundir
                with open('output/phase2_classifier/class_names.json', 'w') as f:
                    json.dump(class_names, f)

    print(f'\nTreino concluído! Melhor Accuracy de Validação: {best_acc:.4f}')
    print("Pesos guardados em: output/phase2_classifier/best_resnet.pth")

if __name__ == '__main__':
    main()