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

## Crops

`data/` is the full frames. `cropped/` is the 960×540 crops (16:9, same as the 1280×720 frame). Position is random. Seed 281.

City street is one crop per frame. On train, highway and residential get more crops per frame until they match city street. Val and test are one crop per frame, so the class counts stay as they are.

| split | city street | highway | residential |
| --- | ---: | ---: | ---: |
| train | 4285 | 4285 | 4285 |
| val | 909 | 386 | 186 |
| test | 918 | 378 | 182 |

Images are in `cropped/train`, `cropped/val`, and `cropped/test`. `filename` in `cropped/crops.csv` is the full image name, `<stem>_<copy>.jpg`.

## Day

Daytime only (`timeofday` is `daytime`). Dawn/dusk stays out. Same crop size and seed. On train, `day_cropped/` matches highway and residential to daytime city street. Val and test are one crop per frame.

Daytime frames, before the extra crops:

| split | city street | highway | residential |
| --- | ---: | ---: | ---: |
| train | 2082 | 898 | 620 |
| val | 491 | 205 | 129 |
| test | 494 | 187 | 113 |

`day_cropped`:

| split | city street | highway | residential |
| --- | ---: | ---: | ---: |
| train | 2082 | 2082 | 2082 |
| val | 491 | 205 | 129 |
| test | 494 | 187 | 113 |

Images are in `day_cropped/train`, `day_cropped/val`, and `day_cropped/test`. `filename` in `day_cropped/crops.csv` is the full image name, `<stem>_<copy>.jpg`.
