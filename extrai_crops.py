import os
import json
import cv2
import random

def generate_split_crops(json_path, images_dirs, output_base_dir, split_ratio=0.8):
    print(f"A ler anotações de: {json_path} ...")
    
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    categories = {cat['id']: cat['name'] for cat in data['categories']}
    
    for split in ['train', 'val']:
        for cat_name in categories.values():
            os.makedirs(os.path.join(output_base_dir, split, cat_name), exist_ok=True)
            
    images_dict = {img['id']: img['file_name'] for img in data['images']}
    
    crops_guardados = {'train': 0, 'val': 0}
    
    for ann in data['annotations']:
        cat_name = categories[ann['category_id']]
        img_filename = images_dict[ann['image_id']]
        
        # O script agora procura em várias pastas para não falhar
        img_path = None
        for d in images_dirs:
            p = os.path.join(d, img_filename)
            if os.path.exists(p):
                img_path = p
                break
                
        if img_path is None:
            continue # Ignora silenciosamente se a imagem não existir
        
        image = cv2.imread(img_path)
        if image is None:
            continue
            
        # AQUI ESTÁ A CORREÇÃO DO FLOAT: Primeiro para decimal, depois para inteiro
        x, y, w, h = map(lambda v: int(float(v)), ann['bbox'])
        
        x, y = max(0, x), max(0, y)
        x2, y2 = min(image.shape[1], x + w), min(image.shape[0], y + h)
        
        if x2 - x <= 5 or y2 - y <= 5:
            continue
            
        crop = image[y:y2, x:x2]
        split = 'train' if random.random() < split_ratio else 'val'
        
        crop_name = f"{img_filename.split('.')[0]}_{ann['id']}.jpg"
        output_path = os.path.join(output_base_dir, split, cat_name, crop_name)
        
        cv2.imwrite(output_path, crop)
        crops_guardados[split] += 1
        
    print(f"Sucesso! Recortes criados em: {output_base_dir}")
    print(f" -> Treino: {crops_guardados['train']} bolas")
    print(f" -> Validação: {crops_guardados['val']} bolas")

if __name__ == "__main__":
    random.seed(42) 
    # Passamos uma lista de pastas onde as imagens podem estar escondidas
    generate_split_crops("new/_annotations.coco.json", ["new", "development_set"], "datasets/classifier_data")