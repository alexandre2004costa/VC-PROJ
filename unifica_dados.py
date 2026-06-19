import os
import shutil

def unificar_datasets():
    print("A iniciar a unificação dos datasets para 1 classe...")
    
    pastas_origem = {
        "princ": "datasets/dataset_principal/8-Ball Pool.yolov8",
        "ext1": "datasets/dataset_extra_1/Pool Billiard.yolov8"
    }
    
    pasta_destino = "datasets/yolo_unified"
    splits = ["train", "valid", "test"] # O Roboflow costuma usar 'valid' em vez de 'val'
    
    # Criar a estrutura de destino
    for split in splits:
        os.makedirs(f"{pasta_destino}/{split}/images", exist_ok=True)
        os.makedirs(f"{pasta_destino}/{split}/labels", exist_ok=True)

    bolas_convertidas = 0
    
    for prefixo, pasta_base in pastas_origem.items():
        if not os.path.exists(pasta_base):
            print(f"AVISO: A pasta {pasta_base} não foi encontrada. Verifica o nome exato.")
            continue
            
        for split in splits:
            img_dir = os.path.join(pasta_base, split, "images")
            lbl_dir = os.path.join(pasta_base, split, "labels")
            
            # Algumas pastas podem não ter 'test', ignoramos
            if not os.path.exists(img_dir) or not os.path.exists(lbl_dir):
                continue
                
            for filename in os.listdir(img_dir):
                # 1. Copiar Imagem com novo nome para evitar conflitos
                novo_nome = f"{prefixo}_{filename}"
                origem_img = os.path.join(img_dir, filename)
                destino_img = os.path.join(pasta_destino, split, "images", novo_nome)
                shutil.copy2(origem_img, destino_img)
                
                # 2. Processar e Copiar a Anotação (.txt)
                nome_txt = filename.rsplit('.', 1)[0] + '.txt'
                origem_txt = os.path.join(lbl_dir, nome_txt)
                destino_txt = os.path.join(pasta_destino, split, "labels", f"{prefixo}_{nome_txt}")
                
                if os.path.exists(origem_txt):
                    with open(origem_txt, 'r') as f_in, open(destino_txt, 'w') as f_out:
                        for linha in f_in:
                            partes = linha.strip().split()
                            if len(partes) >= 5:
                                # Forçar a classe a ser 0 (bola) e manter as coordenadas xywh
                                f_out.write(f"0 {partes[1]} {partes[2]} {partes[3]} {partes[4]}\n")
                                bolas_convertidas += 1

    print(f"Unificação concluída com sucesso! Foram processadas {bolas_convertidas} bolas.")

if __name__ == "__main__":
    unificar_datasets()