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

Those counts are not balanced. City street is the large class.

## Train crops

`cropped/crops.csv` is the train set. `data/splits.csv` is the uncropped frames. Every crop row is a 960×540 window (16:9, same as the 1280×720 frame). Position is random. Seed 281.

City street is one crop per frame. Highway and residential get more crops per frame until each class has 4285.

| scene | frames | crops |
| --- | ---: | ---: |
| city street | 4285 | 4285 |
| highway | 1735 | 4285 |
| residential | 885 | 4285 |

Val and test stay one frame each (the table above).

Uncropped frames stay in `data/train`, `data/val`, and `data/test`. Cropped train images are in `cropped/train`, named `<stem>_<copy>.jpg`.
