"""Exercise the training path without redistributing satellite tables."""
import numpy as np
import pandas as pd
from qassim_nn.data import make_arrays, split_blocks
from qassim_nn.features import INPUT_COLUMNS
from qassim_nn.train import train_model


def test_spatial_training_smoke():
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(rng.uniform(1, 10, (200, len(INPUT_COLUMNS))), columns=INPUT_COLUMNS)
    frame["scl_feb"] = 4
    frame["block"] = np.repeat(np.arange(20), 10)
    frame["label"] = np.where(frame.b08_feb > frame.b04_feb, "green", "other")
    fit, val = split_blocks(frame, 42)
    assert set(fit.block).isdisjoint(val.block)
    x, y, xv, yv, _ = make_arrays(fit, val, ["green", "other"])
    assert np.isfinite(x).all() and np.isfinite(xv).all()
    model, history, best = train_model(
        x, y, xv, yv, n_classes=2, model_cfg=dict(hidden=[16], dropout=0.0),
        train_cfg=dict(lr=0.001, weight_decay=0.0, epochs=2, batch_size=32), seed=0
    )
    assert len(history) == 2 and best["epoch"] in (1, 2)
    assert not model.training

