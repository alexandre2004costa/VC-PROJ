import os
import torch
import cv2
from torchvision import models, transforms
from PIL import Image
# Importamos a classe do teu próprio ficheiro de treino
from train_task2_cnn import YoloUnifiedCountDataset

def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo ativo: {device}")
    
    # 1. Carregar a tua CNN de Regressão Treinada
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(torch.load('output/task2_cnn/best_count_regressor.pth', map_location=device))
    model = model.to(device)
    model.eval()

    # Transformação idêntica à do treino
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Carregar o set de validação unificado (valid)
    dataset = YoloUnifiedCountDataset("datasets/yolo_unified", split='valid', transform=val_transforms)
    
    output_dir = "eval_output/task2_cnn_visual"
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nA gerar imagens anotadas em: {output_dir}...")

    for idx in range(len(dataset)):
        item = dataset.samples[idx]
        img_path = item["path"]
        real_count = item["count"]
        
        # Previsão da Rede Neural
        img_pil = Image.open(img_path).convert("RGB")
        input_tensor = val_transforms(img_pil).unsqueeze(0).to(device)
        
        with torch.no_grad():
            pred_count = model(input_tensor).item()
        
        # OpenCV para desenhar o resultado sobre a imagem original
        img_cv = cv2.imread(img_path)
        
        texto_real = f"Real: {int(real_count)} bolas"
        texto_pred = f"CNN Pred: {pred_count:.2f} (-> {round(pred_count)})"
        
        # Desenhar uma barra preta de fundo no topo para o texto ficar legível
        cv2.rectangle(img_cv, (0, 0), (550, 90), (0, 0, 0), -1)
        cv2.putText(img_cv, texto_real, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(img_cv, texto_pred, (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        
        # Guardar a imagem final
        filename = os.path.basename(img_path)
        cv2.imwrite(os.path.join(output_dir, f"pred_{filename}"), img_cv)

    print(f"\nConcluído com sucesso! {len(dataset)} imagens guardadas.")

if __name__ == '__main__':
    main()