# Al-Qassim land cover with Sentinel-2

How well does a classifier work on places it has never seen? This PyTorch project keeps all pixels in each 3 km block together during splitting. It uses February and August satellite bands, vegetation and water indices, and terrain features to classify seven types of land cover.

## What the spatial test revealed

On 1,511 pixels in 35 held-out blocks, the network reached **0.790 macro F1** against a course gradient boosting reference of 0.771. Water scored 0.943 F1 on only 26 examples. Shrubland was the hardest class, with 0.519 F1 and 0.452 recall. A single score hides that difference.

The baseline validation score was 0.7448. Optuna selected a three-layer network with 512 units per layer at 0.7468 validation macro F1. The final fit used 6,139 pixels for 96 epochs. [Model card](reports/qassim/model_card.md) · [Selected settings](reports/qassim/best_config.json)

## Related experiments

This repository hosts the shared training code for three Tuwaiq Academy studies. Each study answers a different question.

- [Po Valley tuning](https://github.com/FahadZalsabhan/po-valley-tuning) compares 20 Optuna trials in northern Italy.
- [Optimizer experiment](https://github.com/FahadZalsabhan/neural-network-optimizers) fixes the architecture and compares update rules over three seeds.

## Run without the course data

With [uv](https://docs.astral.sh/uv/) installed, the synthetic test checks group separation, preprocessing and a short training loop. The table-dependent tests skip when the Al-Qassim file is missing.

```sh
uv sync --locked --python 3.12
uv run pytest -q
```

## Reproduce an experiment

The original satellite tables and trained weights are excluded. Place an authorized copy of `qassim_landcover_2021.csv` under `data/`. The [feature module](qassim_nn/features.py) defines the inputs. Training also needs projected coordinates `x` and `y` in meters and a `label` column.

```sh
uv run python -m qassim_nn.train --config configs/base.toml --name base --seed 0
uv run python -m qassim_nn.tune --config configs/base.toml --trials 20
uv run python -m qassim_nn.evaluate --config configs/base.toml --best runs/base/best_config.json
uv run python -m qassim_nn.predict data/sample_pixels.csv --models models/base --out predictions.csv
```

For inference supply your own unlabeled CSV with the same input columns. Keep each region's weights and fitted preprocessing together. Load artifacts only from trusted sources.

## Design choices

- [Data splits](qassim_nn/data.py) isolate test blocks before validation. Preprocessing learns medians, scales and categories on fitting rows.
- [Optuna](qassim_nn/tune.py) selects width, depth, dropout, learning rate and weight decay by validation macro F1. The final fit uses the selected epoch count.

The course labels come from WorldCover 2021. Performance outside the region and year remains untested.
