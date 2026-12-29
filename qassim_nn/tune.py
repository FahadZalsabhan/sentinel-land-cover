"""Search hyperparameters with Optuna on the spatial validation blocks."""

import argparse
import json
import time
from pathlib import Path

import optuna

from qassim_nn.data import development_arrays
from qassim_nn.train import load_config, train_model


def suggest(trial: optuna.Trial) -> tuple[dict, dict]:

    width = trial.suggest_categorical(
        "width", [64, 128, 256, 512]
    )

    depth = trial.suggest_int("depth", 1, 3)

    model_cfg = {
        "hidden": [width] * depth,
        "dropout": trial.suggest_float("dropout", 0.0, 0.5)
    }

    train_cfg = {
        "lr": trial.suggest_float(
            "lr", 1e-4, 1e-2, log=True
        ),
        "weight_decay": trial.suggest_float(
            "weight_decay", 1e-4, 0.3, log=True
        ),
        "batch_size": 128,
        "epochs": 100,
        "patience": 25
    }

    return model_cfg, train_cfg


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Optuna search for the land-cover network"
    )

    parser.add_argument(
        "--config",
        default="configs/base.toml"
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=20
    )

    args = parser.parse_args()

    cfg = load_config(args.config)

    X_fit, y_fit, X_val, y_val, classes = development_arrays(cfg)

    def objective(trial: optuna.Trial) -> float:

        model_cfg, train_cfg = suggest(trial)

        _, _, best = train_model(
            X_fit,
            y_fit,
            X_val,
            y_val,
            n_classes=len(classes),
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            seed=0
        )

        trial.set_user_attr("best_epoch", best["epoch"])

        return best["val_f1"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=0)
    )

    start = time.time()

    study.optimize(objective, n_trials=args.trials)

    print(
        f"{len(study.trials)} trials in "
        f"{time.time() - start:.0f} s"
    )

    table = study.trials_dataframe(
        attrs=("number", "value", "params", "user_attrs")
    )

    table.columns = [
        c.replace("params_", "").replace("user_attrs_", "")
        for c in table.columns
    ]

    print("\ntop 5 trials:")

    print(
        table.sort_values("value", ascending=False)
        .head(5)
        .round(4)
        .to_string(index=False)
    )

    best = study.best_trial

    model_cfg, train_cfg = suggest(
        optuna.trial.FixedTrial(best.params)
    )

    choice = {
        "trial": best.number,
        "val_f1": round(best.value, 4),
        "best_epoch": best.user_attrs["best_epoch"],
        "model": model_cfg,
        "train": train_cfg
    }

    folder = Path("runs") / Path(args.config).stem
    folder.mkdir(parents=True, exist_ok=True)

    (folder / "best_config.json").write_text(
        json.dumps(choice, indent=2)
    )

    print("\nchosen:", json.dumps(choice))


if __name__ == "__main__":
    main()