"""Plots for the report. Uses the saved features and the counts already in the doc."""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from skimage.color import rgb2hsv
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "plots"
TRAIN = ROOT / "day_cropped" / "train"
OUT.mkdir(exist_ok=True)

EXAMPLES = [
    ("city street", "b1c66a42-6f7d68ca_0.jpg"),
    ("highway", "b1cebfb7-284f5117_0.jpg"),
    ("residential", "b1d7b3ac-36f2d3b7_0.jpg"),
]


def spatial_hsv(path):
    hsv = rgb2hsv(np.array(Image.open(path).convert("RGB")))
    parts = []
    for region in np.array_split(hsv, 3, axis=0):
        h = np.histogram(region[:, :, 0], bins=36, range=(0, 1))[0].astype(float)
        s = np.histogram(region[:, :, 1], bins=16, range=(0, 1))[0].astype(float)
        v = np.histogram(region[:, :, 2], bins=16, range=(0, 1))[0].astype(float)
        h, s, v = h / h.sum(), s / s.sum(), v / v.sum()
        parts.append(np.concatenate([h, s, v]))
    return np.concatenate(parts)


def save_hsv():
    fig, axes = plt.subplots(3, 4, figsize=(10, 6))
    for row, (name, fname) in enumerate(EXAMPLES):
        img = np.array(Image.open(TRAIN / fname).convert("RGB"))
        hsv = rgb2hsv(img)
        axes[row, 0].imshow(img)
        axes[row, 0].set_ylabel(name)
        axes[row, 0].set_xticks([])
        axes[row, 0].set_yticks([])
        for col, (channel, title) in enumerate((("H", "hue"), ("S", "saturation"), ("V", "value")), start=1):
            # three strips, same bins as the feature
            strips = np.array_split(hsv, 3, axis=0)
            for strip, color in zip(strips, ("C0", "C1", "C2")):
                ch = strip[:, :, col - 1]
                hist, edges = np.histogram(ch, bins=36 if col == 1 else 16, range=(0, 1))
                hist = hist / hist.sum()
                axes[row, col].stairs(hist, edges, color=color)
            axes[row, col].set_title(title if row == 0 else "")
    fig.suptitle("HSV, one train crop. Top, middle, and bottom strip.")
    fig.tight_layout()
    fig.savefig(OUT / "hsv_examples.png", dpi=120)
    plt.close()


def save_hog():
    fig, axes = plt.subplots(3, 2, figsize=(8, 7))
    for row, (name, fname) in enumerate(EXAMPLES):
        gray = np.array(Image.open(TRAIN / fname).convert("L"))
        _, vis = hog(
            gray,
            orientations=9,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            visualize=True,
            channel_axis=None,
        )
        axes[row, 0].imshow(gray, cmap="gray")
        axes[row, 0].set_ylabel(name)
        axes[row, 1].imshow(vis, cmap="gray")
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_title("image")
    axes[0, 1].set_title("HOG")
    fig.tight_layout()
    fig.savefig(OUT / "hog_examples.png", dpi=120)
    plt.close()


def save_variation():
    # counts already in the report
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    tod = ["daytime", "night", "dawn/dusk"]
    axes[0].bar(tod, [5258, 3929, 778])
    axes[0].set_title("Time of day, 10,000 frames")
    axes[0].set_ylabel("frames")
    scenes = ["city street", "highway", "residential"]
    x = np.arange(3)
    w = 0.25
    train = [2082, 898, 620]
    val = [491, 205, 129]
    test = [494, 187, 113]
    axes[1].bar(x - w, train, w, label="train")
    axes[1].bar(x, val, w, label="val")
    axes[1].bar(x + w, test, w, label="test")
    axes[1].set_xticks(x, scenes)
    axes[1].set_title("Daytime, before extra train crops")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "dataset_variation.png", dpi=120)
    plt.close()


def save_recall():
    n = np.array([494, 187, 113])
    cms = {
        "Fourier LR": np.array([[221, 122, 151], [54, 83, 50], [31, 25, 57]]),
        "Fourier SVM": np.array([[209, 176, 109], [41, 111, 35], [29, 48, 36]]),
        "HSV LR": np.array([[226, 145, 123], [25, 129, 33], [35, 32, 46]]),
        "HSV SVM": np.array([[328, 81, 85], [61, 98, 28], [56, 26, 31]]),
        "DINO LR": np.array([[335, 68, 91], [26, 152, 9], [13, 7, 93]]),
        "DINO SVM": np.array([[416, 45, 33], [44, 140, 3], [45, 7, 61]]),
        "ResNet LR": np.array([[329, 68, 97], [30, 143, 14], [23, 11, 79]]),
        "ResNet SVM": np.array([[350, 59, 85], [34, 145, 8], [22, 11, 80]]),
    }
    names = list(cms)
    recall = np.array([np.diag(cm) / n for cm in cms.values()])
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(names))
    w = 0.25
    for i, label in enumerate(["city street", "highway", "residential"]):
        ax.bar(x + (i - 1) * w, recall[:, i], w, label=label)
    ax.set_xticks(x, names, rotation=30, ha="right")
    ax.set_ylabel("test recall")
    ax.set_ylim(0, 1)
    ax.set_title("Test recall by class")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "recall_by_class.png", dpi=120)
    plt.close()
    print("recall")
    print(np.round(recall, 3))


def save_within():
    # brightness and saturation spread inside each class
    crops = pd.read_csv(ROOT / "day_cropped" / "crops.csv")
    train = crops.loc[crops["split"] == "train"]
    rng = np.random.default_rng(281)
    bright, sat, groups = [], [], []
    for scene in ["city street", "highway", "residential"]:
        names = train.loc[train["scene"] == scene, "filename"].to_numpy()
        pick = rng.choice(names, 120, replace=False)
        for name in pick:
            img = np.array(Image.open(TRAIN / name).convert("RGB"))[::8, ::8]
            bright.append(img.mean() / 255)
            sat.append(img.std() / 255)
            groups.append(scene)
    bright, sat, groups = np.array(bright), np.array(sat), np.array(groups)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    data_b = [bright[groups == s] for s in ["city street", "highway", "residential"]]
    data_s = [sat[groups == s] for s in ["city street", "highway", "residential"]]
    axes[0].boxplot(data_b, tick_labels=["city street", "highway", "residential"])
    axes[0].set_title("Mean brightness")
    axes[0].set_ylabel("mean pixel / 255")
    axes[1].boxplot(data_s, tick_labels=["city street", "highway", "residential"])
    axes[1].set_title("Pixel spread")
    fig.suptitle("Within class, 120 train crops each")
    fig.tight_layout()
    fig.savefig(OUT / "within_class.png", dpi=120)
    plt.close()


def save_tsne(feat, title, outfile):
    import run_features as rf
    from sklearn.manifold import TSNE

    X, y = rf.load_split("val")
    Xs = StandardScaler().fit_transform(X[feat])
    T = TSNE(n_components=2, random_state=281, perplexity=30, init="pca", learning_rate="auto").fit_transform(Xs)
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    colors = {"city street": "#4C78A8", "highway": "#F58518", "residential": "#54A24B"}
    for name in ["city street", "highway", "residential"]:
        m = y == name
        ax.scatter(T[m, 0], T[m, 1], s=12, alpha=0.7, c=colors[name], label=name, linewidths=0)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title(title)
    ax.legend(frameon=False, markerscale=1.6)
    fig.tight_layout()
    fig.savefig(OUT / outfile, dpi=150)
    plt.close()
    print("wrote", outfile, flush=True)


def save_hsv_pca():
    crops = pd.read_csv(ROOT / "day_cropped" / "crops.csv")
    train = crops.loc[crops["split"] == "train"]
    x = np.load(ROOT / "feature_extraction" / "x_spatialhsv_train.npy")
    y = train["scene"].to_numpy()
    assert len(x) == len(y)
    rng = np.random.default_rng(281)
    idx = rng.choice(len(x), 1200, replace=False)
    z = PCA(2, random_state=281).fit_transform(StandardScaler().fit_transform(x[idx]))
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for name in ["city street", "highway", "residential"]:
        m = y[idx] == name
        ax.scatter(z[m, 0], z[m, 1], s=8, label=name)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("HSV, 1,200 train crops")
    ax.legend(markerscale=2)
    fig.tight_layout()
    fig.savefig(OUT / "hsv_pca.png", dpi=120)
    plt.close()


def time_features():
    crops = pd.read_csv(ROOT / "day_cropped" / "crops.csv")
    names = crops.loc[crops["split"] == "train", "filename"].head(20)
    paths = [TRAIN / n for n in names]
    # import here so a missing cv2 does not block the other plots
    from lr_svm import fourier_one

    t0 = time.perf_counter()
    for p in paths:
        fourier_one(p)
    fou = (time.perf_counter() - t0) / len(paths)

    t0 = time.perf_counter()
    for p in paths:
        spatial_hsv(p)
    hsv = (time.perf_counter() - t0) / len(paths)

    t0 = time.perf_counter()
    for p in paths:
        gray = np.array(Image.open(p).convert("L"))
        hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), channel_axis=None)
    hog_s = (time.perf_counter() - t0) / len(paths)
    print(f"seconds per image on 20 train crops: fourier {fou:.4f}  hsv {hsv:.4f}  hog {hog_s:.4f}")


if __name__ == "__main__":
    save_hsv()
    save_hog()
    save_variation()
    save_recall()
    save_hsv_pca()
    time_features()
    print("wrote", OUT)
