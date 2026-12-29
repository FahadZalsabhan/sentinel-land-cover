import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import skops.io as sio
import torch

from qassim_nn.features import INPUT_COLUMNS
from qassim_nn.model import make_mlp


def load_model(model_dir: str = "models/base"):

    ckpt = torch.load(
        Path(model_dir) / "qassim_nn_v1.pt",
        weights_only=True,
        map_location="cpu"
    )

    path = Path(model_dir) / "preprocessor.skops"

    allowed = {
        "qassim_nn.features.add_indices",
        "qassim_nn.features.aspect_to_sin_cos",
        "qassim_nn.features.index_names",
        "qassim_nn.features.aspect_names",
        "numpy.dtype"
    }

    untrusted = sio.get_untrusted_types(file=path)

    unknown = set(untrusted) - allowed

    if unknown:
        raise ValueError(f"Unknown types: {unknown}")

    prep = sio.load(
        path,
        trusted=untrusted
    )

    model = make_mlp(
        ckpt["n_in"],
        len(ckpt["classes"]),
        ckpt["model"]["hidden"],
        ckpt["model"]["dropout"]
    )

    model.load_state_dict(ckpt["state_dict"])

    return prep, model.eval(), ckpt["classes"]


def predict_frame(
    df: pd.DataFrame,
    model_dir: str = "models/base"
) -> pd.DataFrame:

    prep, model, classes = load_model(model_dir)

    X = torch.from_numpy(
        prep.transform(
            df[INPUT_COLUMNS]
        ).astype(np.float32)
    )

    with torch.no_grad():

        probs = torch.softmax(
            model(X), dim=1
        ).numpy()

    out = df.copy()

    out["predicted"] = np.array(classes)[
        probs.argmax(1)
    ]

    out["confidence"] = probs.max(1).round(4)

    return out


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Predict land cover for a CSV file"
    )

    parser.add_argument("csv")
    parser.add_argument("--models", default="models/base")
    parser.add_argument("--out", default="predictions.csv")

    args = parser.parse_args()

    out = predict_frame(
        pd.read_csv(args.csv),
        args.models
    )

    out.to_csv(args.out, index=False)

    print(f"{len(out)} pixels -> {args.out}")

    print(
        out["predicted"]
        .value_counts(normalize=True)
        .round(3)
        .to_string()
    )

    print(
        f"Pixels with confidence < 0.5: "
        f"{(out['confidence'] < 0.5).mean():.1%}"
    )


if __name__ == "__main__":
    main()