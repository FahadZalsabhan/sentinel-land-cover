# Model card - Po Valley land-cover network v1.0.0

## Model
Multi-layer perceptron with hidden layers [128].
ReLU activation and dropout 0.31.
AdamW learning rate 0.0021.
Weight decay 0.25.
Batch size 128, 88 epochs, seed 0.

## Intended use
Classify 7 land-cover classes using Sentinel-2 data.
February and August 2021.

## Training data
4674 pixels in 140 spatial blocks.
Settings selected using Optuna on validation blocks.

## Evaluation (2026-12-29)
Test macro F1: 0.844
Test samples: 1182
Test blocks: 35
Gradient boosting reference: 0.840

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| bare | 0.638 | 0.759 | 0.693 | 58 |
| built_up | 0.871 | 0.888 | 0.879 | 303 |
| cropland | 0.862 | 0.862 | 0.862 | 304 |
| grassland | 0.694 | 0.712 | 0.703 | 118 |
| tree | 0.865 | 0.816 | 0.840 | 299 |
| water | 0.966 | 0.949 | 0.957 | 59 |
| wetland | 1.000 | 0.951 | 0.975 | 41 |

## Known limitations
- WorldCover labels may contain errors.
- Rare classes have fewer samples.
- Performance may change across regions and years.
