import argparse
import json
from datetime import date
from pathlib import Path

import skops.io as sio
import torch
from sklearn.metrics import classification_report, f1_score

from qassim_nn.data import load_table, make_arrays, split_blocks
from qassim_nn.train import load_config, train_model


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Final training and test evaluation"
    )

    parser.add_argument("--config", default="configs/base.toml")
    parser.add_argument("--best", required=True)

    args = parser.parse_args()

    cfg = load_config(args.config)
    folder = Path("models") / Path(args.config).stem
    if (folder / "model_card.md").exists():
        raise SystemExit("Evaluation already exists. Inspect the saved model card.")
    chosen = json.loads(Path(args.best).read_text())

    model_cfg = chosen["model"]
    train_cfg = chosen["train"]
    epochs = chosen["best_epoch"]

    print("Configuration:", model_cfg, train_cfg, epochs)

    df = load_table(cfg)

    classes = sorted(df["label"].unique())

    train, test = split_blocks(
        df,
        cfg["data"]["test_seed"]
    )

    X_train, y_train, X_test, y_test, prep = make_arrays(
        train, test, classes
    )

    model, _, _ = train_model(
        X_train,
        y_train,
        n_classes=len(classes),
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        seed=0,
        epochs=epochs
    )

    model.eval()

    with torch.no_grad():

        pred = model(
            torch.from_numpy(X_test)
        ).argmax(1).numpy()

    test_f1 = f1_score(
        y_test, pred, average="macro"
    )

    report = classification_report(
        y_test,
        pred,
        target_names=classes,
        output_dict=True,
        zero_division=0
    )

    ref = cfg["reference"]

    print(
        f"TEST macro F1: {test_f1:.3f} | "
        f"Reference: {ref['test_macro_f1']:.3f}"
    )

    print(
        classification_report(
            y_test,
            pred,
            target_names=classes,
            digits=3,
            zero_division=0
        )
    )

    folder.mkdir(parents=True, exist_ok=True)

    torch.save({
        "state_dict": model.state_dict(),
        "classes": classes,
        "n_in": X_train.shape[1],
        "model": model_cfg,
        "train": train_cfg,
        "epochs": epochs
    }, folder / "qassim_nn_v1.pt")

    sio.dump(
        prep,
        folder / "preprocessor.skops"
    )

    rows = "\n".join(
        f"| {c} | {report[c]['precision']:.3f} | "
        f"{report[c]['recall']:.3f} | "
        f"{report[c]['f1-score']:.3f} | "
        f"{int(report[c]['support'])} |"
        for c in classes
    )

    card = f"""# Model card - {cfg['data']['region']} land-cover network v1.0.0

## Model
Multi-layer perceptron with hidden layers {model_cfg['hidden']}.
ReLU activation and dropout {model_cfg['dropout']:.2f}.
AdamW learning rate {train_cfg['lr']:.4f}.
Weight decay {train_cfg['weight_decay']:.2f}.
Batch size {train_cfg['batch_size']}, {epochs} epochs, seed 0.

## Intended use
Classify {len(classes)} land-cover classes using Sentinel-2 data.
February and August 2021.

## Training data
{len(train)} pixels in {train['block'].nunique()} spatial blocks.
Settings selected using Optuna on validation blocks.

## Evaluation ({date.today().isoformat()})
Test macro F1: {test_f1:.3f}
Test samples: {len(test)}
Test blocks: {test['block'].nunique()}
Gradient boosting reference: {ref['test_macro_f1']:.3f}

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
{rows}

## Known limitations
- WorldCover labels may contain errors.
- Rare classes have fewer samples.
- Performance may change across regions and years.
"""

    (folder / "model_card.md").write_text(
        card,
        encoding="utf-8"
    )

    print("Model and preprocessing saved successfully.")


if __name__ == "__main__":
    main()