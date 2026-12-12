"""2D PCA of the saved ResNet-50 features, plus a short extraction timing."""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch import nn
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "plots"
FEAT = ROOT / "feature_extraction"

crops = pd.read_csv(ROOT / "day_cropped" / "crops.csv")
train = crops.loc[crops["split"] == "train", ["filename", "scene"]]
z = np.load(FEAT / "train_resnet50.npz")
# resnet file is sorted by filename
order = np.argsort(train["filename"].to_numpy(), kind="mergesort")
x = z["features"]
y = train["scene"].to_numpy()[order]
assert list(z["filenames"]) == sorted(train["filename"])

rng = np.random.default_rng(281)
idx = rng.choice(len(x), 1200, replace=False)
xs = StandardScaler().fit_transform(x[idx])
pca = PCA(2, random_state=281).fit(xs)
pts = pca.transform(xs)
fig, ax = plt.subplots(figsize=(5.5, 4))
for name in ["city street", "highway", "residential"]:
    m = y[idx] == name
    ax.scatter(pts[m, 0], pts[m, 1], s=8, label=name)
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_title("ResNet-50, 1,200 train crops")
ax.legend(markerscale=2)
fig.tight_layout()
fig.savefig(OUT / "resnet_pca.png", dpi=120)
plt.close()
print("pca2", round(float(pca.explained_variance_ratio_.sum()), 3), flush=True)

device = torch.device("cpu")
model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
model.fc = nn.Identity()
model.requires_grad_(False)
model.eval()
tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
names = train["filename"].head(8)
t0 = time.perf_counter()
with torch.inference_mode():
    for name in names:
        img = tf(Image.open(ROOT / "day_cropped" / "train" / name).convert("RGB")).unsqueeze(0)
        model(img)
dt = (time.perf_counter() - t0) / len(names)
print(f"resnet seconds per image on 8 crops: {dt:.3f}", flush=True)
