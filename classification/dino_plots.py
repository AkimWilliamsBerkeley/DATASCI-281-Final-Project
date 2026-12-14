"""2D PCA and t-SNE for the DINO features. Val only for t-SNE."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

import run_features as rf

OUT = Path(__file__).resolve().parent / "plots"
OUT.mkdir(exist_ok=True)

data, labels = {}, {}
for split in ("train", "val"):
    data[split], labels[split] = rf.load_split(split)

colors = {"city street": "#4C78A8", "highway": "#F58518", "residential": "#54A24B"}

Xtr = StandardScaler().fit_transform(data["train"]["DINO"])
pca = PCA(n_components=2, random_state=281).fit(Xtr)
Z = pca.transform(Xtr)
# plot a subset so the points don't pile up
rng = np.random.default_rng(281)
idx = rng.choice(len(Z), size=1200, replace=False)

fig, ax = plt.subplots(figsize=(6.2, 4.4))
for name in rf.LABELS:
    m = labels["train"][idx] == name
    ax.scatter(Z[idx][m, 0], Z[idx][m, 1], s=8, alpha=0.55, c=colors[name], label=name, linewidths=0)
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_title("DINO, 1,200 train crops")
ax.legend(frameon=False, markerscale=2)
fig.tight_layout()
fig.savefig(OUT / "dino_pca.png", dpi=150)
plt.close()

# explained variance on more components
pca50 = PCA(n_components=50, random_state=281).fit(Xtr)
fig, ax = plt.subplots(figsize=(6.2, 3.6))
ax.plot(np.arange(1, 51), np.cumsum(pca50.explained_variance_ratio_), color="#4C78A8")
ax.set_xlabel("Components")
ax.set_ylabel("Cumulative variance")
ax.set_ylim(0, 1)
ax.set_title("DINO, cumulative variance")
fig.tight_layout()
fig.savefig(OUT / "dino_pca_variance.png", dpi=150)
plt.close()
print("pca cum50", round(pca50.explained_variance_ratio_.sum(), 3), flush=True)

Xva = StandardScaler().fit_transform(data["val"]["DINO"])
T = TSNE(n_components=2, random_state=281, perplexity=30, init="pca", learning_rate="auto").fit_transform(Xva)
fig, ax = plt.subplots(figsize=(6.2, 4.4))
for name in rf.LABELS:
    m = labels["val"] == name
    ax.scatter(T[m, 0], T[m, 1], s=12, alpha=0.7, c=colors[name], label=name, linewidths=0)
ax.set_xlabel("t-SNE 1")
ax.set_ylabel("t-SNE 2")
ax.set_title("DINO, t-SNE on val")
ax.legend(frameon=False, markerscale=1.6)
fig.tight_layout()
fig.savefig(OUT / "dino_tsne.png", dpi=150)
plt.close()
print("wrote", OUT, flush=True)
