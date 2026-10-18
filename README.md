# DATASCI 281 Final Project

Scene classification on [dgural/bdd100k](https://huggingface.co/datasets/dgural/bdd100k).

Classes: `city street`, `highway`, `residential`.

`data/splits.csv` is the split. Use this file, not whatever split Hugging Face shows.

## Split

- 70% train, 15% val, 15% test
- grouped by video id (the filename before the `-`), so frames from the same clip stay in one set
- seed 281
- `undefined`, `parking lot`, `tunnel`, and `gas stations` are `excluded`

| split | city street | highway | residential |
| --- | ---: | ---: | ---: |
| train | 4285 | 1735 | 885 |
| val | 909 | 386 | 186 |
| test | 918 | 378 | 182 |

## What's actually in that Hugging Face link

It is the 10,000 BDD100K validation images (1280x720), plus labels in `samples.json`. It is not the full 100k, and it does not already have a train/val/test split. The viewer "train" split (20,001 rows) is the 10k photos, the 10k drivable-area masks, and the preview gif counted as one pile. That view does not include the scene labels.

Scene labels on these 10k images:

| scene | images |
| --- | ---: |
| city street | 6112 |
| highway | 2499 |
| residential | 1253 |
| undefined | 53 |
| parking lot | 49 |
| tunnel | 27 |
| gas stations | 7 |

Images are not in this repo. Download `data/<filename>` from the dataset link.
