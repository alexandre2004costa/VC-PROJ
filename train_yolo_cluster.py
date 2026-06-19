from ultralytics import YOLO

def main():
    print("A iniciar o treino do YOLO (Caçador de Bolas) no Cluster...")
    
    # 1. Carregar um modelo pré-treinado mais robusto (Medium)
    # Se quiseres a versão mais recente, podes usar 'yolo11m.pt'
    model = YOLO('yolov8m.pt')
    
    # 2. Iniciar o treino com Data Augmentation Agressivo
    results = model.train(
        data='caminho/para/o/teu/dataset_unificado.yaml', # <- ATUALIZA ESTE CAMINHO
        epochs=100,             # No cluster podes puxar pelas epochs
        imgsz=960,              # Manter alta resolução porque as bolas são pequenas
        batch=16,               # Ajusta para 32 ou 64 se a placa gráfica do cluster aguentar
        device=0,               # Assume que vais usar o GPU 0 (muda se necessário)
        
        # --- Parâmetros de Data Augmentation ---
        hsv_h=0.015,            # Variação de Hue (Matiz)
        hsv_s=0.7,              # Variação de Saturação (ajuda com reflexos)
        hsv_v=0.4,              # Variação de Brilho (ajuda com sombras da mesa)
        degrees=25.0,           # Rotação até 25 graus
        translate=0.1,          # Deslocamento da imagem
        scale=0.5,              # Zoom in e Zoom out (ensina a ver bolas de longe e de perto)
        fliplr=0.5,             # Espelhar horizontalmente
        flipud=0.5,             # Espelhar verticalmente (útil em vistas top-down)
        mosaic=1.0,             # Ativa o Mosaic Augmentation (crucial para pequenos objetos)
        mixup=0.1,              # Sobrepõe imagens ligeiramente
        
        # --- Guardar os resultados ---
        project='output/task3_cluster',
        name='yolov8m_1class_heavy_aug',
        exist_ok=True
    )
    
    print("Treino concluído! Valida a pasta 'output/task3_cluster/yolov8m_1class_heavy_aug' para ver as métricas.")

if __name__ == '__main__':
    main()
