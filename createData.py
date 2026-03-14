import os
import shutil

def match_and_copy_annotations(images_dir, annotations_dir, output_dir):
    """
    Matches images from images_dir with annotations from annotations_dir
    by comparing the prefix before the first '_'.
    Copies matched annotation files to output_dir with their original names.
    
    Parameters:
    - images_dir: folder with your development_set images
    - annotations_dir: folder with Roboflow annotation .txt files
    - output_dir: folder where matched annotations will be copied
    """
    os.makedirs(output_dir, exist_ok=True)

    # Build prefix map from your images: prefix -> filename
    image_prefixes = list()
    for fname in os.listdir(images_dir):
        if fname.lower().endswith((".jpg", ".jpeg", ".png")):
            prefix = fname.split("_")[0]
            image_prefixes.append(prefix)

    print(image_prefixes)
    # Find matching annotations by prefix
    matched   = []
    unmatched = []

    for fname in os.listdir(annotations_dir):
        if fname.lower().endswith((".jpg", ".jpeg", ".png")):
            prefix = fname.split("_")[0]
            if prefix in image_prefixes:
                matched.append((prefix, fname))
            else:
                unmatched.append(fname)

    print(f"Matched  : {len(matched)}")
    print(f"Unmatched: {len(unmatched)}")
    for img, ann in matched:
        print(f"  {img} → {ann}")

    print(len(matched), "annotations will be copied to", output_dir)
    for img, ann in matched:
        src_path = os.path.join(annotations_dir, ann)
        dst_path = os.path.join(output_dir, ann)
        shutil.copy(src_path, dst_path)
        
    return matched


# Run it
matched = match_and_copy_annotations(
    images_dir       = "development_set",
    annotations_dir  = "original_images/train",
    output_dir       = "new"
)