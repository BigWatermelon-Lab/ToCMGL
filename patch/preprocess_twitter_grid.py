import os
import glob
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
from tqdm import tqdm

GRID_SIZE = 4  # 4x4 = 16 Patch
DATASET_ROOT = '/root/autodl-tmp/ghh/dataset/Twitter/data' 
OUTPUT_DIR_BASE = '/root/autodl-tmp/ghh/ToCMGL-main/features_grid' 
OUTPUT_DIR = os.path.join(OUTPUT_DIR_BASE, f'Twitter_{GRID_SIZE}x{GRID_SIZE}')

RESIZE_DIM = 224 
BATCH_SIZE = 128 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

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

def get_image_paths(dataset_root):
    print(f"Scanning images in: {dataset_root} ...")
    image_paths = []

    extensions = ['**/*.jpg', '**/*.jpeg', '**/*.png', '**/*.JPG', '**/*.PNG']
    
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(dataset_root, ext), recursive=True))
    
    image_paths = sorted(list(set(image_paths)))
    print(f"Found {len(image_paths)} images.")
    return image_paths

def split_image_into_grid(image: Image.Image, grid_size: int):
    w, h = image.size
    patch_w = w // grid_size
    patch_h = h // grid_size
    
    patches = []
    for i in range(grid_size):
        for j in range(grid_size):
            left, top = j * patch_w, i * patch_h
            right, bottom = (j + 1) * patch_w, (i + 1) * patch_h
            patch = image.crop((left, top, right, bottom))
            patches.append(patch)
    return patches

def main():
    if not os.path.exists(DATASET_ROOT):
        print(f"Error: Dataset root not found: {DATASET_ROOT}")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Output Directory: {OUTPUT_DIR}")

    feature_extractor = get_feature_extractor()
    transform = get_transform(RESIZE_DIM)

    image_paths = get_image_paths(DATASET_ROOT)

    if not image_paths:
        print("No images found.")
        return

    # 错误日志
    error_log = []

    for image_path in tqdm(image_paths, desc="Extracting Twitter Features"):
        try:

            filename_with_ext = os.path.basename(image_path)
            file_id = os.path.splitext(filename_with_ext)[0]
            
            output_filename = f"{file_id}_nodes.pt"
            output_path = os.path.join(OUTPUT_DIR, output_filename)

            if os.path.exists(output_path):
                continue
                
            img = Image.open(image_path).convert("RGB")

            patches = split_image_into_grid(img, grid_size=GRID_SIZE)

            all_patch_features = []

            patch_tensors = torch.stack([transform(p) for p in patches]).to(DEVICE)
            
            with torch.no_grad():
                # [16, 2048, 7, 7]
                feature_maps = feature_extractor(patch_tensors)
                # Global Average Pooling -> [16, 2048, 1, 1]
                features = torch.nn.functional.adaptive_avg_pool2d(feature_maps, (1, 1))
                # Flatten -> [16, 2048]
                features = features.view(features.size(0), -1)
                
                node_features = features.cpu()

            # 验证维度
            expected_shape = (GRID_SIZE * GRID_SIZE, 2048)
            if node_features.shape != expected_shape:
                print(f"[Warn] Shape mismatch for {file_id}: {node_features.shape}")
                continue
            
            torch.save(node_features, output_path)

        except Exception as e:
            error_log.append(f"{image_path}: {str(e)}")
            continue

    print(f"\nDone! Features saved to {OUTPUT_DIR}")
    if error_log:
        print(f"Failed images ({len(error_log)}):")
        for log in error_log[:5]:
            print(log)
        if len(error_log) > 5:
            print("...")

if __name__ == '__main__':
    main()