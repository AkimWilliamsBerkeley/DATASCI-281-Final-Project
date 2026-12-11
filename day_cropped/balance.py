import csv
import random
from collections import defaultdict
from pathlib import Path

SEED = 281
W, H = 1280, 720
CROP_W, CROP_H = 960, 540  # 16:9, same as the frame

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "splits.csv"
CROPS = ROOT / "day_cropped" / "crops.csv"


def apply_crop(image, x, y, w, h):
    return image[y : y + h, x : x + w]


def source_filename(filename, copy):
    # crops.csv stores the saved name, stem_copy.jpg; data/ still has the original frame
    p = Path(filename)
    marker = f"_{copy}"
    stem = p.stem
    if stem.endswith(marker):
        stem = stem[: -len(marker)]
    return stem + p.suffix


def write_images(splits=("train", "val", "test")):
    import cv2

    rows = list(csv.DictReader(CROPS.open(encoding="utf-8")))
    n = 0
    for r in rows:
        if r["split"] not in splits:
            continue
        out_dir = ROOT / "day_cropped" / r["split"]
        out_dir.mkdir(parents=True, exist_ok=True)
        img = cv2.imread(str(ROOT / "data" / r["split"] / source_filename(r["filename"], r["copy"])))
        crop = apply_crop(img, int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"]))
        cv2.imwrite(str(out_dir / r["filename"]), crop)
        n += 1
        if n % 2000 == 0:
            print(n)
    print(n)


def main():
    rows = list(csv.DictReader(SPLITS.open(encoding="utf-8")))
    groups = {s: defaultdict(list) for s in ("train", "val", "test")}
    for r in rows:
        if (
            r["split"] in groups
            and r["scene"] in ("city street", "highway", "residential")
            and r["timeofday"] == "daytime"
        ):
            groups[r["split"]][r["scene"]].append(r)

    rng = random.Random(SEED)
    out = []
    for split in ("train", "val", "test"):
        n_large = len(groups[split]["city street"])
        for scene in ("city street", "highway", "residential"):
            files = sorted(groups[split][scene], key=lambda r: r["filename"])
            # val and test stay at the real class counts, one crop each
            if split != "train" or scene == "city street":
                counts = {r["filename"]: 1 for r in files}
            else:
                k = n_large // len(files)
                extra = n_large - k * len(files)
                order = files[:]
                rng.shuffle(order)
                extra_names = {r["filename"] for r in order[:extra]}
                counts = {r["filename"]: k + (r["filename"] in extra_names) for r in files}

            for r in files:
                for i in range(counts[r["filename"]]):
                    x = rng.randrange(0, W - CROP_W + 1)
                    y = rng.randrange(0, H - CROP_H + 1)
                    stem = Path(r["filename"]).stem
                    out.append({
                        **r,
                        "filename": f"{stem}_{i}.jpg",
                        "copy": i,
                        "x": x,
                        "y": y,
                        "w": CROP_W,
                        "h": CROP_H,
                    })

    out.sort(key=lambda r: (r["scene"], r["filename"], r["copy"]))
    fields = ["filename", "video_id", "scene", "weather", "timeofday", "split", "copy", "x", "y", "w", "h"]
    with CROPS.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out)

    from collections import Counter
    print(Counter((r["split"], r["scene"]) for r in out))


if __name__ == "__main__":
    main()
    write_images()
