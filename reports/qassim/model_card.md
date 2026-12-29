# Model card - Al-Qassim land-cover network v1.0.0

## Model
Multi-layer perceptron with hidden layers [512, 512, 512].
ReLU activation and dropout 0.47.
AdamW learning rate 0.0002.
Weight decay 0.01.
Batch size 128, 96 epochs, seed 0.

## Intended use
Classify 7 land-cover classes using Sentinel-2 data.
February and August 2021.

## Training data
6139 pixels in 135 spatial blocks.
Settings selected using Optuna on validation blocks.

## Evaluation (2026-12-29)
Test macro F1: 0.790
Test samples: 1511
Test blocks: 35
Gradient boosting reference: 0.771

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| bare | 0.899 | 0.924 | 0.912 | 474 |
| built_up | 0.873 | 0.932 | 0.902 | 281 |
| cropland | 0.801 | 0.652 | 0.719 | 388 |
| grassland | 0.547 | 0.745 | 0.631 | 141 |
| shrubland | 0.609 | 0.452 | 0.519 | 62 |
| tree | 0.895 | 0.921 | 0.908 | 139 |
| water | 0.926 | 0.962 | 0.943 | 26 |

## Known limitations
- WorldCover labels may contain errors.
- Rare classes have fewer samples.
- Performance may change across regions and years.
