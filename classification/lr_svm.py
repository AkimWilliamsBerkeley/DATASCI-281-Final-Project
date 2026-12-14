"""Logistic regression and SVM on the daytime Fourier features.

Train vectors are the ones already saved in feature_extraction/.
Val and test vectors are built here the same way, then left on disk.
The full search, with half of val and the RBF gamma grid, is run_features.py.
"""

import csv
import time
from pathlib import Path

import cv2
import numpy as np
from numpy import fft
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
CROPS = ROOT / "day_cropped" / "crops.csv"
FEAT = ROOT / "feature_extraction"
LABELS = ["city street", "highway", "residential"]

# same bands as FourierAnalysis.ipynb
LOW = 0.3
HIGH = 0.5


def directional_features(Fmag):
    ydim, xdim = Fmag.shape
    y, x = np.indices((ydim, xdim))
    dx = (x - xdim // 2) / (xdim / 2)
    dy = (y - ydim // 2) / (ydim / 2)
    radius = np.sqrt(dx**2 + dy**2)

    low = radius < LOW
    medium = (radius >= LOW) & (radius < HIGH)
    high = radius >= HIGH
    vertical = np.abs(dx) > 2 * np.abs(dy)
    horizontal = np.abs(dy) > 2 * np.abs(dx)
    total = np.sum(Fmag) - Fmag[ydim // 2, xdim // 2]

    return np.array([
        np.sum(Fmag[vertical & low]) / total,
        np.sum(Fmag[vertical & medium]) / total,
        np.sum(Fmag[vertical & high]) / total,
        np.sum(Fmag[horizontal & low]) / total,
        np.sum(Fmag[horizontal & medium]) / total,
        np.sum(Fmag[horizontal & high]) / total,
    ], dtype=np.float32)


def fourier_one(path):
    # grayscale, Hanning window, then the six directional bands
    f = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    ydim, xdim = f.shape
    win = np.outer(np.hanning(ydim), np.hanning(xdim))
    Fmag = np.abs(fft.fftshift(fft.fft2(f * win)))
    return directional_features(Fmag)


def crop_rows(split):
    rows = [r for r in csv.DictReader(CROPS.open(encoding="utf-8")) if r["split"] == split]
    rows.sort(key=lambda r: r["filename"])
    return rows


def fourier_paths(split):
    # train was saved without the _train suffix
    if split == "train":
        return FEAT / "x_fourier.npy", FEAT / "y_fourier.npy"
    return FEAT / f"x_fourier_{split}.npy", FEAT / f"y_fourier_{split}.npy"


def build_fourier(split):
    # one row per daytime crop, same order as sorted filenames
    rows = crop_rows(split)
    X = np.zeros((len(rows), 6), dtype=np.float32)
    y = []
    img_dir = ROOT / "day_cropped" / split
    for i, row in enumerate(rows):
        X[i] = fourier_one(img_dir / row["filename"])
        y.append(row["scene"])
        if (i + 1) % 500 == 0:
            print(f"{split} {i + 1}/{len(rows)}", flush=True)
    y = np.array(y)
    x_path, y_path = fourier_paths(split)
    np.save(x_path, X)
    np.save(y_path, y)
    print(f"saved {x_path.name} {X.shape}", flush=True)
    return X, y


def load_fourier(split):
    x_path, y_path = fourier_paths(split)
    if x_path.exists() and y_path.exists():
        return np.load(x_path), np.load(y_path)
    print(f"building Fourier features for {split}", flush=True)
    return build_fourier(split)


def fit_predict(model, X_train, y_train, X):
    scaler = StandardScaler().fit(X_train)
    t0 = time.perf_counter()
    model.fit(scaler.transform(X_train), y_train)
    train_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    pred = model.predict(scaler.transform(X))
    infer_s = time.perf_counter() - t1
    return pred, train_s, infer_s


def choose(name, grid, X_train, y_train, X_val, y_val):
    # pick the setting with the highest val accuracy
    best = None
    for label, model in grid:
        pred, train_s, infer_s = fit_predict(model, X_train, y_train, X_val)
        acc = accuracy_score(y_val, pred)
        print(f"  {label}  val {acc:.3f}  train {train_s:.2f}s", flush=True)
        if best is None or acc > best["val"]:
            best = {"name": name, "label": label, "model": model, "val": acc, "train_s": train_s}
    return best


def report_split(tag, model, X_train, y_train, X, y):
    pred, train_s, infer_s = fit_predict(model, X_train, y_train, X)
    acc = accuracy_score(y, pred)
    print(f"\n{tag} {acc:.3f}  infer {infer_s:.3f}s on {len(y)} images")
    print(classification_report(y, pred, labels=LABELS, digits=3))
    print(confusion_matrix(y, pred, labels=LABELS))
    return acc, infer_s


def main():
    X_train, y_train = load_fourier("train")
    X_val, y_val = load_fourier("val")
    X_test, y_test = load_fourier("test")
    print("shapes", X_train.shape, X_val.shape, X_test.shape, flush=True)

    lr_grid = [
        (f"C={c}", LogisticRegression(C=c, max_iter=2000))
        for c in (0.01, 0.1, 1, 10)
    ]
    svm_grid = [
        (f"{kernel} C={c}", SVC(kernel=kernel, C=c))
        for kernel in ("linear", "rbf")
        for c in (0.1, 1, 10)
    ]

    print("logistic regression")
    lr = choose("logistic regression", lr_grid, X_train, y_train, X_val, y_val)
    print("svm")
    svm = choose("svm", svm_grid, X_train, y_train, X_val, y_val)

    for picked in (lr, svm):
        print(f"\n=== {picked['name']}  chosen {picked['label']}  val {picked['val']:.3f} ===")
        train_acc, _ = report_split("train", picked["model"], X_train, y_train, X_train, y_train)
        report_split("val", picked["model"], X_train, y_train, X_val, y_val)
        test_acc, test_infer = report_split("test", picked["model"], X_train, y_train, X_test, y_test)
        print(f"summary {picked['name']} {picked['label']} train {train_acc:.3f} val {picked['val']:.3f} test {test_acc:.3f} fit {picked['train_s']:.2f}s test_infer {test_infer:.3f}s")


if __name__ == "__main__":
    main()
