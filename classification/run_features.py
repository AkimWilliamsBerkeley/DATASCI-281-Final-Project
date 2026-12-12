"""Logistic regression and SVM for Fourier, HSV, DINO, and ResNet.

Val is split in half by class. We keep the setting whose worse half is the best.
C and the RBF gamma are both in that search. Test is scored once.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "feature_extraction"
LABELS = ["city street", "highway", "residential"]

crops = pd.read_csv(ROOT / "day_cropped" / "crops.csv")


def csv_names(split):
    return crops.loc[crops["split"] == split, "filename"].to_numpy()


def scenes_sorted(split):
    sub = crops.loc[crops["split"] == split, ["filename", "scene"]]
    return sub.sort_values("filename")["scene"].to_numpy()


def align_csv_order(x, split):
    # Yu's rows follow crops.csv. Fourier and ResNet are sorted by filename.
    return x[np.argsort(csv_names(split), kind="mergesort")]


def load_split(split):
    if split == "train":
        fou = np.load(FEAT / "x_fourier.npy")
        y = np.load(FEAT / "y_fourier.npy")
        hsv = np.load(FEAT / "x_spatialhsv_train.npy")
        dino = np.load(FEAT / "x_dino_train.npy")
        res = np.load(FEAT / "train_resnet50.npz")
    else:
        fou = np.load(FEAT / f"x_fourier_{split}.npy")
        y = np.load(FEAT / f"y_fourier_{split}.npy")
        hsv = np.load(FEAT / f"x_spatialhsv_{split}.npy")
        dino = np.load(FEAT / f"x_dino_{split}.npy")
        res = np.load(FEAT / f"{split}_resnet50.npz")

    hsv = align_csv_order(hsv, split)
    dino = align_csv_order(dino, split)
    assert np.array_equal(y, scenes_sorted(split))
    assert list(res["filenames"]) == sorted(csv_names(split))
    n = len(y)
    assert fou.shape[0] == hsv.shape[0] == dino.shape[0] == res["features"].shape[0] == n
    return {"Fourier": fou, "HSV": hsv, "DINO": dino, "ResNet50": res["features"]}, y


def val_halves(y):
    # stratified, seed 281. tune picks the setting. check is not used for that.
    rng = np.random.default_rng(281)
    tune, check = [], []
    for lab in LABELS:
        idx = np.flatnonzero(y == lab)
        rng.shuffle(idx)
        mid = len(idx) // 2
        tune.append(idx[:mid])
        check.append(idx[mid:])
    return np.concatenate(tune), np.concatenate(check)


def search(grid, Xtr, ytr, Xva, yva, tune, check):
    scaler = StandardScaler().fit(Xtr)
    Xtr_s = scaler.transform(Xtr)
    Xva_s = scaler.transform(Xva)
    best = None
    for label, model in grid:
        t0 = time.perf_counter()
        model.fit(Xtr_s, ytr)
        fit_s = time.perf_counter() - t0
        pred = model.predict(Xva_s)
        acc = accuracy_score(yva[tune], pred[tune])
        chk = accuracy_score(yva[check], pred[check])
        full = accuracy_score(yva, pred)
        # both halves have to be decent. the worse half is what we rank on.
        pick = min(acc, chk)
        print(f"  {label}  tune {acc:.3f}  check {chk:.3f}  worse {pick:.3f}  full val {full:.3f}  fit {fit_s:.2f}s", flush=True)
        if best is None or pick > best["pick"]:
            best = {"label": label, "model": model, "tune": acc, "check": chk, "pick": pick, "val": full, "fit": fit_s}
    return best, scaler


def score_chosen(best, scaler, Xtr, ytr, Xte, yte):
    model = clone(best["model"])
    Xtr_s = scaler.transform(Xtr)
    Xte_s = scaler.transform(Xte)
    t0 = time.perf_counter()
    model.fit(Xtr_s, ytr)
    fit_s = time.perf_counter() - t0
    pred_tr = model.predict(Xtr_s)
    t1 = time.perf_counter()
    pred_te = model.predict(Xte_s)
    infer_s = time.perf_counter() - t1
    cm = confusion_matrix(yte, pred_te, labels=LABELS)
    return {
        "train_acc": accuracy_score(ytr, pred_tr),
        "test_acc": accuracy_score(yte, pred_te),
        "fit_s": fit_s,
        "infer_s": infer_s,
        "cm": cm,
    }


def main():
    data, labels = {}, {}
    for split in ("train", "val", "test"):
        data[split], labels[split] = load_split(split)
        print(split, {k: v.shape for k, v in data[split].items()}, flush=True)

    lr_grid = [
        (f"C={c}", LogisticRegression(C=c, max_iter=2000))
        for c in (0.0001, 0.001, 0.01, 0.1, 1, 10)
    ]
    rows = []
    tune, check = val_halves(labels["val"])
    print(f"val halves {len(tune)} / {len(check)}", flush=True)
    for feat in ("Fourier", "HSV", "DINO", "ResNet50"):
        Xtr = data["train"][feat]
        Xva = data["val"][feat]
        Xte = data["test"][feat]
        ytr, yva, yte = labels["train"], labels["val"], labels["test"]
        # libsvm linear is slow at 2048-d, so ResNet uses liblinear. RBF still searches gamma.
        if Xtr.shape[1] > 1000:
            linear = [(f"linear C={c}", LinearSVC(C=c, max_iter=2000, dual=False)) for c in (0.1, 1, 10)]
        else:
            linear = [(f"linear C={c}", SVC(kernel="linear", C=c)) for c in (0.1, 1, 10)]
        rbf = [
            (f"rbf C={c} gamma={gamma}", SVC(kernel="rbf", C=c, gamma=gamma))
            for c in (0.1, 1, 10)
            for gamma in ("scale", 0.01, 0.001)
        ]
        for model_name, grid in (("logistic regression", lr_grid), ("svm", linear + rbf)):
            print(f"\n{feat}  {model_name}", flush=True)
            best, scaler = search(grid, Xtr, ytr, Xva, yva, tune, check)
            scored = score_chosen(best, scaler, Xtr, ytr, Xte, yte)
            print(
                f"chosen {best['label']}  train {scored['train_acc']:.3f}  "
                f"val {best['val']:.3f}  test {scored['test_acc']:.3f}  "
                f"fit {scored['fit_s']:.2f}s  test infer {scored['infer_s']:.3f}s",
                flush=True,
            )
            print(scored["cm"], flush=True)
            rows.append({
                "feature": feat,
                "model": model_name,
                "setting": best["label"],
                "train_acc": round(scored["train_acc"], 3),
                "tune_acc": round(best["tune"], 3),
                "check_acc": round(best["check"], 3),
                "val_acc": round(best["val"], 3),
                "test_acc": round(scored["test_acc"], 3),
                "fit_s": round(scored["fit_s"], 2),
                "test_infer_s": round(scored["infer_s"], 3),
                "cm": scored["cm"].tolist(),
            })

    out = pd.DataFrame(rows)
    path = ROOT / "classification" / "split_results.csv"
    out.drop(columns=["cm"]).to_csv(path, index=False)
    print(out.drop(columns=["cm"]).to_string(index=False), flush=True)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
