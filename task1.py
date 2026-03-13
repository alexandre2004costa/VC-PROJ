import json
import cv2
import os
import numpy as np


def load_input(json_path):
    """
    Lê o ficheiro JSON de entrada e devolve a lista de caminhos das imagens.

    Parâmetros:
    - json_path: caminho para o ficheiro input.json

    Retorna:
    - lista de paths das imagens
    """
    with open(json_path, "r") as f:
        data = json.load(f)
    return data["image_path"]


def ensure_dir(path):
    """
    Garante que uma pasta existe.
    Se não existir, é criada automaticamente.

    Parâmetros:
    - path: caminho da pasta a criar/verificar
    """
    os.makedirs(path, exist_ok=True)


def detect_table(image):
    """
    Deteta a mesa de bilhar com base na cor azul.

    Estratégia:
    1. Converter a imagem para HSV
    2. Criar uma máscara com os píxeis azuis (limites apertados para ignorar fundo)
    3. Limpar ruído com operações morfológicas
    4. Encontrar os contornos
    5. Escolher o contorno mais provável da mesa com base em área + proximidade ao centro
    6. Envolver o contorno (Convex Hull) para ignorar buracos e tacos
    7. Aproximar esse contorno a um polígono de exatamente 4 pontos

    Parâmetros:
    - image: imagem original lida com OpenCV

    Retorna:
    - approx: polígono aproximado da mesa (4 pontos)
    - mask: máscara binária da segmentação azul
    """

    # Converter a imagem de BGR para HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Intervalo de azul que representa a mesa (limites apertados para focar apenas 
    # no azul vibrante do pano da mesa e ignorar as zonas escuras do fundo)
    lower_blue = np.array([90, 80, 80])
    upper_blue = np.array([130, 255, 255])

    # Criar máscara binária:
    # branco onde a imagem está dentro do intervalo azul
    # preto no resto
    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # Kernel usado nas operações morfológicas
    kernel = np.ones((7, 7), np.uint8)

    # Fecho morfológico:
    # ajuda a fechar pequenos buracos dentro da região azul
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Abertura morfológica:
    # ajuda a remover pequenos ruídos isolados
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # Encontrar contornos externos da máscara
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Se não houver contornos, não foi possível detetar a mesa
    if not contours:
        return None, mask

    # Centro da imagem
    # A ideia é favorecer contornos perto do centro,
    # porque a mesa costuma estar aproximadamente centrada
    h, w = image.shape[:2]
    cx, cy = w // 2, h // 2

    best_contour = None
    best_score = -float('inf')

    # Percorrer todos os contornos para escolher o melhor candidato
    for c in contours:

        # Área do contorno
        area = cv2.contourArea(c)

        # Ignorar contornos muito pequenos
        if area < 5000:
            continue

        # Calcular momentos para obter o centro do contorno
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue

        x = int(M["m10"] / M["m00"])
        y = int(M["m01"] / M["m00"])

        # Distância do centro do contorno ao centro da imagem
        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

        # Score simples:
        # queremos contornos grandes e perto do centro
        score = area - dist * 200

        if score > best_score:
            best_score = score
            best_contour = c

    # Se nenhum contorno válido foi encontrado
    if best_contour is None:
        return None, mask

    # Envolver o contorno (Convex Hull): funciona como um elástico à volta da mesa, 
    # ignorando as reentrâncias causadas pelos buracos ou braço do jogador
    hull = cv2.convexHull(best_contour)

    # Aproximar o polígono forçando a procura por exatamente 4 pontos
    # Vamos aumentar o epsilon gradualmente até o polígono ter exatamente 4 vértices
    peri = cv2.arcLength(hull, True)
    approx = None
    
    for i in range(1, 100):
        epsilon = (i * 0.005) * peri
        approx_temp = cv2.approxPolyDP(hull, epsilon, True)
        
        # Se encontramos exatamente 4 pontos, paramos a procura
        if len(approx_temp) == 4:
            approx = approx_temp
            break
        # Se reduziu para menos de 4 pontos (ex: triângulo), quebramos para não estragar mais
        elif len(approx_temp) < 4:
            break

    # Se o ciclo acima falhar e não encontrar exatamente 4 pontos,
    # usamos o minAreaRect como fallback para garantir um quadrilátero (retângulo envolvente)
    if approx is None or len(approx) != 4:
        rect = cv2.minAreaRect(hull)
        box = cv2.boxPoints(rect)
        approx = np.int32(box).reshape(-1, 1, 2)

    return approx, mask


def draw_table(image, table_quad):
    """
    Desenha o polígono detetado da mesa sobre a imagem original.

    Também desenha:
    - os vértices do polígono
    - o índice de cada ponto

    Parâmetros:
    - image: imagem original
    - table_quad: polígono da mesa

    Retorna:
    - imagem de debug com a mesa desenhada
    """
    debug = image.copy()

    if table_quad is not None:
        # Desenhar o contorno da mesa
        cv2.drawContours(debug, [table_quad], -1, (0, 255, 0), 3)

        # Transformar o array no formato Nx2
        pts = table_quad.reshape(-1, 2)

        # Desenhar cada ponto e respetivo índice
        for i, (x, y) in enumerate(pts):
            cv2.circle(debug, (int(x), int(y)), 6, (0, 0, 255), -1)
            cv2.putText(
                debug,
                str(i),
                (int(x) + 8, int(y) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

    return debug


def process_image(image_path, debug_dir):
    """
    Processa uma imagem individual.

    Passos:
    1. Ler a imagem
    2. Detetar a mesa
    3. Criar imagem de debug com a mesa desenhada
    4. Guardar a máscara e a imagem de debug
    5. Preparar a estrutura de output

    Para já, ainda não são detetadas bolas.
    Por isso, o resultado devolve num_balls = 0 e balls = [].

    Parâmetros:
    - image_path: caminho da imagem a processar
    - debug_dir: pasta onde guardar outputs de debug

    Retorna:
    - dicionário com o resultado da imagem
    """

    # Ler imagem do disco
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(f"Erro a carregar imagem: {image_path}")

    # Detetar a mesa e obter a máscara azul
    table_quad, mask = detect_table(image)

    if table_quad is None:
        raise ValueError("Não foi possível detetar a mesa")

    # Criar imagem de debug com a mesa desenhada
    debug_image = draw_table(image, table_quad)

    # Obter nome base do ficheiro
    base_name = os.path.basename(image_path)
    name, ext = os.path.splitext(base_name)

    # Caminhos onde vamos guardar os outputs intermédios
    debug_path = os.path.join(debug_dir, f"{name}_table_debug{ext}")
    mask_path = os.path.join(debug_dir, f"{name}_mask.png")

    # Guardar imagem de debug e máscara
    cv2.imwrite(debug_path, debug_image)
    cv2.imwrite(mask_path, mask)

    # Estrutura de output final da imagem
    # Nesta fase ainda não temos deteção de bolas
    result = {
        "image_path": image_path,
        "num_balls": 0,
        "balls": []
    }

    return result


def main():
    """
    Função principal do programa.

    Responsável por:
    1. Definir paths de input e output
    2. Garantir que as pastas de output existem
    3. Ler a lista de imagens do JSON
    4. Processar cada imagem
    5. Guardar todos os resultados em output.json
    """

    input_json = "example_json/input.json"
    output_json = "output/output.json"
    debug_dir = "output/debug"

    # Garantir que as pastas necessárias existem
    ensure_dir("output")
    ensure_dir(debug_dir)

    # Ler lista de imagens (se não encontrar o JSON, avisa e sai)
    try:
        image_paths = load_input(input_json)
    except FileNotFoundError:
        print(f"Atenção: O ficheiro {input_json} não foi encontrado. Cria-o ou ajusta o caminho.")
        return

    results = []

    # Processar cada imagem individualmente
    for path in image_paths:
        print("Processing:", path)

        try:
            res = process_image(path, debug_dir)
            results.append(res)

        except Exception as e:
            print("Erro:", e)

            # Mesmo em caso de erro, manter a estrutura do output
            results.append({
                "image_path": path,
                "num_balls": 0,
                "balls": []
            })

    # Guardar resultados finais em JSON
    with open(output_json, "w") as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    main()