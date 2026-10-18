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

Images are not in this repo. Download `data/<filename>` from the dataset link.
