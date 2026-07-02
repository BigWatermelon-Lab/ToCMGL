import os
import glob
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
from tqdm import tqdm

GRID_SIZE = 4

DATASET_ROOT_BASE = '/root/autodl-tmp/ghh/dataset/RPCD/RPCD'

OUTPUT_DIR_BASE = '/root/autodl-tmp/ghh/ToCMGL-main/features_grid' 
OUTPUT_DIR = os.path.join(OUTPUT_DIR_BASE, f'RPCD_{GRID_SIZE}x{GRID_SIZE}')

RESIZE_DIM = 224 
BATCH_SIZE = 64  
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

    print(f"Image_path: {dataset_root}")
    image_paths = []

    years = [str(year) for year in range(2009, 2023) if year != 2013]
    for year in years:
        year_folder = os.path.join(dataset_root, year, 'photocritique', 'images')
        if os.path.isdir(year_folder):
            for fmt in ('*.jpg', '*.jpeg', '*.png', '*.JPG'):
                image_paths.extend(glob.glob(os.path.join(year_folder, fmt)))
    print(f"Image counts: {len(image_paths)}.")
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

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"All files of feature have deposited in {OUTPUT_DIR}")

    feature_extractor = get_feature_extractor()
    transform = get_transform(RESIZE_DIM)

    image_paths = get_image_paths(DATASET_ROOT_BASE)

    if not image_paths:
        print(f"Wrong! This path do not have any images.")
        return

    for image_path in tqdm(image_paths, desc="Extract image features"):
        try:

            original_filename_base = os.path.splitext(os.path.basename(image_path))[0]
            output_filename = f"{original_filename_base}_nodes.pt"
            output_path = os.path.join(OUTPUT_DIR, output_filename)
            
            if os.path.exists(output_path):
                continue
                
            img = Image.open(image_path).convert("RGB")

            patches = split_image_into_grid(img, grid_size=GRID_SIZE)

            all_patch_features = []
            with torch.no_grad():
                for i in range(0, len(patches), BATCH_SIZE):
                    batch_patches = patches[i:i + BATCH_SIZE]

                    batch_tensors = torch.stack([transform(p) for p in batch_patches]).to(DEVICE)

                    feature_maps = feature_extractor(batch_tensors)

                    features = torch.nn.functional.adaptive_avg_pool2d(feature_maps, (1, 1))
                    features = features.view(features.size(0), -1) # 展平为 [batch_size, 2048]
                    
                    all_patch_features.append(features.cpu())

            node_features = torch.cat(all_patch_features, dim=0)

            expected_shape = (GRID_SIZE * GRID_SIZE, 2048)
            if node_features.shape != expected_shape:
                print(f"\n[警告] 图像 {image_path} 的特征维度不匹配! "
                      f"期望: {expected_shape}, 得到: {node_features.shape}")
                continue
            
            torch.save(node_features, output_path)

        except Exception as e:

            continue

    print(f"\nPreprocessing for RPCD complete! All {GRID_SIZE}x{GRID_SIZE} grid node features are saved in {OUTPUT_DIR}")

if __name__ == '__main__':
    main()