from ultralytics import YOLO

def main():
    print("A iniciar o treino do YOLO (Caçador de Bolas) no Cluster...")
    
    # Faz download automático do YOLOv8 Medium
    model = YOLO('yolov8m.pt') 
    
    results = model.train(
        data='datasets/yolo_unified.yaml', # O ficheiro que acabámos de criar
        epochs=100,             
        imgsz=960,              
        batch=16,               
        device=0,               # Muda para "cuda" se tiveres GPU disponível
        
        # Data Augmentation Agressivo
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, 
        degrees=25.0, translate=0.1, scale=0.5, 
        fliplr=0.5, flipud=0.5, mosaic=1.0, mixup=0.1,
        
        project='output/phase1_yolo',
        name='yolov8m_1class_heavy_aug',
        exist_ok=True
    )

if __name__ == '__main__':
    main()