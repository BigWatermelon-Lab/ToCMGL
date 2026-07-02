import os
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
from tqdm import tqdm

DATASET_ROOT = '/root/autodl-tmp/ghh/dataset/PCCD_PGPA_strict_to_AVA_beta005' 
OUTPUT_DIR_BASE = '/root/autodl-tmp/ghh/ToCMGL-main/features_grid' 
GRID_SIZE = 4
OUTPUT_DIR = os.path.join(OUTPUT_DIR_BASE, f'PCCD_{GRID_SIZE}x{GRID_SIZE}_pgpa')

RESIZE_DIM = 224 
BATCH_SIZE = 64 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_feature_extractor():
    model = models.resnet50(pretrained=True)
    model = torch.nn.Sequential(*list(model.children())[:-2])
    model = model.to(DEVICE)
    model.eval()
    return model

def get_transform(resize_dim):
    return transforms.Compose([
        transforms.Resize((resize_dim, resize_dim)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

def get_all_files(dataset_root):

    print(f"Scanning files in: {dataset_root}")
    all_files = []
    
    if not os.path.exists(dataset_root):
        print(f"Error: Path {dataset_root} does not exist!")
        return []

    for entry in os.scandir(dataset_root):
        if entry.is_file() and not entry.name.startswith('.'):
            all_files.append(entry.path)
            
    all_files.sort()
    print(f"Found {len(all_files)} files.")
    return all_files

def split_image_into_grid(image: Image.Image, grid_size: int):
    w, h = image.size
    patch_w = w // grid_size
    patch_h = h // grid_size
    patches = []
    for i in range(grid_size):
        for j in range(grid_size):
            left, top = j * patch_w, i * patch_h
            right, bottom = (j + 1) * patch_w, (i + 1) * patch_h
            patches.append(image.crop((left, top, right, bottom)))
    return patches

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Output Directory: {OUTPUT_DIR}")
    
    feature_extractor = get_feature_extractor()
    transform = get_transform(RESIZE_DIM)
    
    image_paths = get_all_files(DATASET_ROOT)
    
    if not image_paths:
        print("ERROR: No files found!")
        return

    success_count = 0
    fail_count = 0

    for image_path in tqdm(image_paths, desc="Extracting PCCD"):
        try:
            filename = os.path.basename(image_path)

            file_id = os.path.splitext(filename)[0]
            
            output_path = os.path.join(OUTPUT_DIR, f"{file_id}_nodes.pt")

            if os.path.exists(output_path):
                success_count += 1
                continue
                
            try:
                img = Image.open(image_path).convert("RGB")
            except Exception:
                fail_count += 1
                continue

            patches = split_image_into_grid(img, GRID_SIZE)
            
            patch_tensors = torch.stack([transform(p) for p in patches]).to(DEVICE)

            with torch.no_grad():
                feature_maps = feature_extractor(patch_tensors)
                # Pooling: [16, 2048, 1, 1]
                features = torch.nn.functional.adaptive_avg_pool2d(feature_maps, (1, 1))
                # Flatten: [16, 2048]
                features = features.view(features.size(0), -1).cpu()

            expected_shape = (GRID_SIZE * GRID_SIZE, 2048)
            if features.shape != expected_shape:
                print(f"\n[Warn] Dimension mismatch for {filename}: {features.shape}")
                fail_count += 1
                continue

            torch.save(features, output_path)
            success_count += 1
            
        except Exception as e:
            print(f"\nError processing {image_path}: {e}")
            fail_count += 1

    print(f"\nPreprocessing for PCCD complete! All {GRID_SIZE}x{GRID_SIZE} grid node features are saved in {OUTPUT_DIR}")

if __name__ == '__main__':
    main()