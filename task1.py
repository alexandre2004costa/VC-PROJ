import json
import cv2
import os


def load_input(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)
    return data["image_path"]


def process_image(image_path):
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(f"Erro a carregar imagem: {image_path}")

    result = {
        "image_path": image_path,
        "num_balls": 0,
        "balls": []
    }

    return result


def main():

    input_json = "example_json/input.json"
    output_json = "output/output.json"

    image_paths = load_input(input_json)

    results = []

    for path in image_paths:
        print("Processing:", path)

        try:
            res = process_image(path)
            results.append(res)

        except Exception as e:
            print("Erro:", e)

    with open(output_json, "w") as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    main()