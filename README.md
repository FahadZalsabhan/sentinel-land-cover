# Mapping land cover with Sentinel-2

Can a neural network distinguish crops, grassland and other land-cover classes in locations it has never seen? This project trains a separate PyTorch classifier for Al-Qassim and the Po Valley. It keeps pixels in the same 3 km block together when splitting the data.

## Results on held-out blocks

| Region | Baseline validation macro F1 | Tuned validation macro F1 | Test macro F1 | Course boosting reference |
|---|---:|---:|---:|---:|
| [Al-Qassim](reports/qassim/model_card.md) | 0.7448 | 0.7468 | 0.790 | 0.771 |
| [Po Valley](reports/po_valley/model_card.md) | 0.7752 | 0.7855 | 0.844 | 0.840 |

Both tests covered 35 spatial blocks. The Po Valley gap of 0.004 gives little reason to prefer one model based on this split alone. Bare ground had the lowest Po Valley F1 at 0.693. The models use WorldCover labels for 2021, so these scores measure agreement with that product.

## Run without the course data

With [uv](https://docs.astral.sh/uv/) installed, the synthetic test checks group separation, preprocessing and a short training loop. The table-dependent tests skip when the Al-Qassim file is missing.

```sh
uv sync --locked --python 3.12
uv run pytest -q
```

## Reproduce an experiment

The original satellite tables and trained weights are excluded. Place an authorized copy of `qassim_landcover_2021.csv` or `po_valley_landcover_2021.csv` under `data/`. The [feature module](qassim_nn/features.py) defines the inputs. Training also needs projected coordinates `x` and `y` in meters and a `label` column.

```sh
uv run python -m qassim_nn.train --config configs/po_valley.toml --name po_valley --seed 0
uv run python -m qassim_nn.tune --config configs/po_valley.toml --trials 20
uv run python -m qassim_nn.evaluate --config configs/po_valley.toml --best runs/po_valley/best_config.json
uv run python -m qassim_nn.predict data/sample_pixels.csv --models models/po_valley --out predictions.csv
```

For inference supply your own unlabeled CSV with the same input columns. For Al-Qassim replace `po_valley` with `base` in the commands. Keep each region's weights and fitted preprocessing together. Load artifacts only from trusted sources.

## Design choices

- [Data splits](qassim_nn/data.py) isolate test blocks before validation. Preprocessing learns medians, scales and categories on fitting rows.
- [Optuna](qassim_nn/tune.py) selects width, depth, dropout, learning rate and weight decay by validation macro F1. The final fit uses the selected epoch count.
- [Optimizer study](optimizers.ipynb) compares three seeds on Po Valley validation blocks. Install Matplotlib and Jupyter separately for this optional notebook.

Adapted from Tuwaiq Academy's deep learning coursework. The model cards record the original course runs. The public code separates artifacts by region and adds a synthetic smoke test.
