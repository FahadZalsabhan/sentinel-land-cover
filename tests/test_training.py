"""Fast checks that catch most training bugs before long runs."""

import numpy as np
from pathlib import Path
import pytest

from qassim_nn.data import development_arrays
from qassim_nn.train import load_config, train_model


CFG = load_config("configs/base.toml")

if not Path(CFG["data"]["table"]).is_file():
    pytest.skip("Requires the Al-Qassim course table", allow_module_level=True)

X_FIT, Y_FIT, X_VAL, Y_VAL, CLASSES = development_arrays(CFG)

SMALL = {
    "lr": 1e-3,
    "weight_decay": 0.0,
    "batch_size": 64,
    "epochs": 5,
    "patience": None
}


def test_arrays_are_finite_and_standardised():

    assert X_FIT.shape[1] == X_VAL.shape[1] == 38

    assert np.isfinite(X_FIT).all() and np.isfinite(X_VAL).all()

    assert abs(X_FIT[:, :21].mean()) < 1e-3


def test_overfit_one_batch():

    _, history, _ = train_model(
        X_FIT[:64],
        Y_FIT[:64],
        n_classes=len(CLASSES),
        model_cfg={"hidden": [128, 64], "dropout": 0.0},
        train_cfg={**SMALL, "epochs": 200},
        seed=0
    )

    assert history[-1]["train_loss"] < 0.05


def test_same_seed_same_result():

    runs = [
        train_model(
            X_FIT, Y_FIT, X_VAL, Y_VAL,
            n_classes=len(CLASSES),
            model_cfg=CFG["model"],
            train_cfg=SMALL,
            seed=0
        )[1]
        for _ in range(2)
    ]

    assert runs[0] == runs[1]