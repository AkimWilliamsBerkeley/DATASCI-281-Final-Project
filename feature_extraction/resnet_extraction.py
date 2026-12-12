"""Extract frozen ResNet-50 features for day_cropped train, val, and test.

Install dependencies: pip install torch torchvision pillow numpy

Run from root: python feature_extraction/resnet_extraction.py
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / 'feature_extraction'
BATCH_SIZE = 32
SPLITS = ('train', 'val', 'test')

class SceneImages(Dataset):
    def __init__(self, paths):
        self.paths = paths
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert('RGB'))


def extract_split(model, device, split):
    image_dir = ROOT / 'day_cropped' / split
    paths = sorted(p for p in image_dir.iterdir())
    loader = DataLoader(SceneImages(paths), batch_size=BATCH_SIZE, shuffle=False)
    features = np.empty((len(paths), 2048), dtype=np.float32)
    offset = 0
    with torch.inference_mode():
        for images in loader:
            batch = model(images.to(device)).cpu().numpy()
            features[offset:offset + len(batch)] = batch
            offset += len(batch)

    output = OUTPUT_DIR / f'{split}_resnet50.npz'
    np.savez_compressed(
        output,
        features=features,
        filenames=np.asarray([p.name for p in paths]),
    )
    print(f'Saved {output.name}: {features.shape}', flush=True)


def main():
    device = torch.device(
        'cuda' if torch.cuda.is_available()
        else 'mps' if torch.backends.mps.is_available() else 'cpu'
    )
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Identity()
    model.requires_grad_(False)
    model.eval().to(device)
    print(f'Extracting features on {device}', flush=True)
    for split in SPLITS:
        extract_split(model, device, split)


if __name__ == '__main__':
    main()
