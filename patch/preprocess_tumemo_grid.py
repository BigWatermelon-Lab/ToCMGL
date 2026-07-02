import os
import glob
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
from tqdm import tqdm

# --- 1. 配置参数 ---
GRID_SIZE = 4  # 4x4 = 16 patches
DATASET_ROOT = '/root/autodl-tmp/ghh/dataset/TumEmo/all_data'
OUTPUT_DIR_BASE = '/root/autodl-tmp/ghh/ToCMGL-main/features_grid' 
OUTPUT_DIR = os.path.join(OUTPUT_DIR_BASE, f'TumEmo_{GRID_SIZE}x{GRID_SIZE}')

RESIZE_DIM = 224 
BATCH_SIZE = 64  
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# --- 2. 模型与预处理 ---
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

# --- 3. 获取所有图片路径 (针对 TumEmo 的扁平结构) ---
def get_image_paths(dataset_root):
    print(f"Scanning images in: {dataset_root}")
    image_paths =[]
    for fmt in ('*.jpg', '*.jpeg', '*.png', '*.JPG'):
        image_paths.extend(glob.glob(os.path.join(dataset_root, fmt)))
    print(f"Found {len(image_paths)} images in TumEmo.")
    return image_paths

# --- 4. 切图逻辑 ---
def split_image_into_grid(image: Image.Image, grid_size: int):
    w, h = image.size
    patch_w = w // grid_size
    patch_h = h // grid_size
    
    patches =[]
    for i in range(grid_size):
        for j in range(grid_size):
            left, top = j * patch_w, i * patch_h
            right, bottom = (j + 1) * patch_w, (i + 1) * patch_h
            patches.append(image.crop((left, top, right, bottom)))
            
    return patches

# --- 5. 主函数 ---
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"All TumEmo feature files will be saved in {OUTPUT_DIR}")

    feature_extractor = get_feature_extractor()
    transform = get_transform(RESIZE_DIM)

    image_paths = get_image_paths(DATASET_ROOT)

    if not image_paths:
        print(f"Error! No images found in: {DATASET_ROOT}")
        return

    success_count = 0
    fail_count = 0

    for image_path in tqdm(image_paths, desc="Extracting TumEmo features"):
        try:
            # 提取纯净 ID (例如: 11.jpg -> 11)
            # 完美匹配 json 中的 "image": ["11"]
            file_id = os.path.splitext(os.path.basename(image_path))[0]
            output_filename = f"{file_id}_nodes.pt"
            output_path = os.path.join(OUTPUT_DIR, output_filename)
            
            # 断点续传
            if os.path.exists(output_path):
                success_count += 1
                continue
                
            img = Image.open(image_path).convert("RGB")
            
            patches = split_image_into_grid(img, grid_size=GRID_SIZE)
            patch_tensors = torch.stack([transform(p) for p in patches]).to(DEVICE)
            
            with torch.no_grad():
                feature_maps = feature_extractor(patch_tensors)
                features = torch.nn.functional.adaptive_avg_pool2d(feature_maps, (1, 1))
                node_features = features.view(features.size(0), -1).cpu()

            expected_shape = (GRID_SIZE * GRID_SIZE, 2048)
            if node_features.shape != expected_shape:
                print(f"\n[Warning] Shape mismatch for image {file_id}! Expected: {expected_shape}, Got: {node_features.shape}")
                fail_count += 1
                continue
            
            torch.save(node_features, output_path)
            success_count += 1

        except Exception as e:
            print(f"\n[Error] Failed to process file {image_path}: {e}")
            fail_count += 1
            continue

    print(f"\nPreprocessing for TumEmo complete!")
    print(f"Success: {success_count} | Failed/Skipped: {fail_count}")
    print(f"Features saved in: {OUTPUT_DIR}")

if __name__ == '__main__':
    main()