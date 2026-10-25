import csv
import random
from collections import defaultdict
from pathlib import Path

SEED = 281
W, H = 1280, 720
CROP_W, CROP_H = 960, 540  # 16:9, same as the frame

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "splits.csv"
CROPS = ROOT / "cropped" / "crops.csv"


def apply_crop(image, x, y, w, h):
    return image[y : y + h, x : x + w]


def main():
    rows = list(csv.DictReader(SPLITS.open(encoding="utf-8")))
    train = defaultdict(list)
    for r in rows:
        if r["split"] == "train" and r["scene"] in ("city street", "highway", "residential"):
            train[r["scene"]].append(r)

    n_large = len(train["city street"])
    rng = random.Random(SEED)
    out = []

    for scene in ("city street", "highway", "residential"):
        files = sorted(train[scene], key=lambda r: r["filename"])
        if scene == "city street":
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
                out.append({
                    **r,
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
    print(Counter(r["scene"] for r in out))


if __name__ == "__main__":
    main()
