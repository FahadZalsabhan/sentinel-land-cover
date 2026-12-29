"""Feature definitions and preprocessing shared by training, tuning and evaluation."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


BANDS = ["b02", "b03", "b04", "b08", "b11", "b12"]
DATES = ["feb", "aug"]

BAND_COLUMNS = [f"{b}_{d}" for d in DATES for b in BANDS]

INDEX_COLUMNS = [
    f"{i}_{d}" for d in DATES for i in ("ndvi", "ndbi", "mndwi")
] + ["ndvi_diff"]

NUMERIC_COLUMNS = BAND_COLUMNS + INDEX_COLUMNS + ["elevation_m", "slope_deg"]

INPUT_COLUMNS = BAND_COLUMNS + [
    "elevation_m", "slope_deg", "aspect_deg", "scl_feb"
]


def add_indices(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with NDVI, NDBI, MNDWI for both dates and the NDVI difference."""

    out = df.copy()

    for d in DATES:

        out[f"ndvi_{d}"] = (
            (out[f"b08_{d}"] - out[f"b04_{d}"]) /
            (out[f"b08_{d}"] + out[f"b04_{d}"])
        )

        out[f"ndbi_{d}"] = (
            (out[f"b11_{d}"] - out[f"b08_{d}"]) /
            (out[f"b11_{d}"] + out[f"b08_{d}"])
        )

        out[f"mndwi_{d}"] = (
            (out[f"b03_{d}"] - out[f"b11_{d}"]) /
            (out[f"b03_{d}"] + out[f"b11_{d}"])
        )

    out["ndvi_diff"] = out["ndvi_feb"] - out["ndvi_aug"]

    return out.replace([np.inf, -np.inf], np.nan)


def aspect_to_sin_cos(angles) -> np.ndarray:

    radians = np.deg2rad(np.asarray(angles, dtype=float))

    return np.column_stack([
        np.sin(radians).ravel(),
        np.cos(radians).ravel()
    ])


def index_names(transformer, names):
    return list(names) + INDEX_COLUMNS


def aspect_names(transformer, names):
    return ["aspect_sin", "aspect_cos"]


def make_preprocessor() -> Pipeline:
    """Indices -> impute -> standardise; aspect as sin/cos; SCL one-hot."""

    columns = ColumnTransformer([

        ("num",
         make_pipeline(
             SimpleImputer(strategy="median", add_indicator=True),
             StandardScaler()
         ),
         NUMERIC_COLUMNS),

        ("aspect",
         FunctionTransformer(
             aspect_to_sin_cos,
             feature_names_out=aspect_names
         ),
         ["aspect_deg"]),

        ("scl",
         OneHotEncoder(
             handle_unknown="infrequent_if_exist",
             min_frequency=50,
             sparse_output=False
         ),
         ["scl_feb"])

    ])

    return make_pipeline(
        FunctionTransformer(
            add_indices,
            feature_names_out=index_names
        ),
        columns
    )