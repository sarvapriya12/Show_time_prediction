"""Model building. Preprocessing lives inside one sklearn Pipeline so the API
and the training code can never disagree (no train/serve skew).

Only plain sklearn classes are used, so model.joblib loads anywhere.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODELS = {
    "ridge": Ridge,
    "random_forest": RandomForestRegressor,
    "gradient_boosting": GradientBoostingRegressor,
    "hist_gradient_boosting": HistGradientBoostingRegressor,
}


def feature_columns(cols: dict) -> list[str]:
    return list(cols["numeric"]) + list(cols["categorical"])


def build_pipeline(model_name: str, model_params: dict, cols: dict, seed: int) -> Pipeline:
    """Impute + scale numeric, one-hot the text columns, then the regressor."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=False)),
                        ("scale", StandardScaler())])
    categorical = OneHotEncoder(handle_unknown="ignore")
    pre = ColumnTransformer([("num", numeric, list(cols["numeric"])),
                             ("cat", categorical, list(cols["categorical"]))])
    kwargs = dict(model_params)
    if model_name != "ridge":
        kwargs["random_state"] = seed
    return Pipeline([("pre", pre), ("model", MODELS[model_name](**kwargs))])


def time_split(df: pd.DataFrame, date_col: str, fraction: float):
    """Oldest rows fit, newest `fraction` of rows score (never a random split)."""
    df = df.sort_values(date_col, kind="stable")
    cut = int(len(df) * (1 - fraction))
    return df.iloc[:cut], df.iloc[cut:]


def predict_clipped(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Occupancy is a percentage, so predictions live in [0, 100]."""
    return np.clip(pipe.predict(X), 0.0, 100.0)


def mae(pipe: Pipeline, df: pd.DataFrame, cols: dict) -> float:
    return float(mean_absolute_error(df[cols["target"]], predict_clipped(pipe, df[feature_columns(cols)])))
