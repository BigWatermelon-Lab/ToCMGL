import os
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
from tqdm import tqdm

GRID_SIZE = 4
DATASET_ROOT = '/root/autodl-tmp/ghh/dataset/Yelp/photos'  
OUTPUT_DIR_BASE = '/root/autodl-tmp/ghh/ToCMGL-main/features_grid' 
OUTPUT_DIR = os.path.join(OUTPUT_DIR_BASE, f'Yelp_{GRID_SIZE}x{GRID_SIZE}')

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
    print(f"Scanning images in: {dataset_root}")
    image_paths =[]

    for root, _, files in os.walk(dataset_root):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                image_paths.append(os.path.join(root, file))
    print(f"Found {len(image_paths)} images in Yelp.")
    return image_paths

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

def main():
    if not os.path.exists(DATASET_ROOT):
        print(f"Error: Dataset root not found: {DATASET_ROOT}")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"All Yelp feature files will be saved in {OUTPUT_DIR}")

    feature_extractor = get_feature_extractor()
    transform = get_transform(RESIZE_DIM)
    image_paths = get_image_paths(DATASET_ROOT)

    success_count, fail_count = 0, 0

    for image_path in tqdm(image_paths, desc="Extracting Yelp features"):
        try:
            file_id = os.path.splitext(os.path.basename(image_path))[0]
            output_path = os.path.join(OUTPUT_DIR, f"{file_id}_nodes.pt")
            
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

            if node_features.shape != (GRID_SIZE * GRID_SIZE, 2048):
                fail_count += 1
                continue
            
            torch.save(node_features, output_path)
            success_count += 1

        except Exception as e:
            fail_count += 1
            continue

    print(f"\nPreprocessing for Yelp complete! Success: {success_count}, Failed: {fail_count}")

if __name__ == '__main__':
    main()