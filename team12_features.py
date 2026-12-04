"""Team 12 — shared feature engineering and pipeline (same steps as Week 2 / Week 3).

The app and the notebook both import from this file, so the saved joblib pipeline
can be loaded anywhere this module is available.
"""
from functools import partial

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42
RUSH_HOURS = [7, 8, 9, 16, 17, 18, 19]
RAW_FEATURES = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday",
                "weathersit", "temp", "atemp", "hum", "windspeed"]


def merge_rare_weather(d):
    """Weather type 4 (heavy rain/snow) has only 3 rows -> merge it with type 3."""
    d = d.copy()
    d["weathersit"] = d["weathersit"].replace(4, 3)
    return d


def zeros_to_missing(d):
    """Humidity 0 and wind speed 0 are treated as sensor errors -> missing (median later)."""
    d = d.copy()
    d["hum"] = d["hum"].replace(0, np.nan)
    d["windspeed"] = d["windspeed"].replace(0, np.nan)
    return d


def add_cyclical_hour(d):
    """Hour on a circle: 23:00 and 00:00 become neighbours."""
    d = d.copy()
    d["hr_sin"] = np.sin(2 * np.pi * d["hr"] / 24)
    d["hr_cos"] = np.cos(2 * np.pi * d["hr"] / 24)
    return d


def add_rush_hour(d):
    """1 if it is a working day AND a commute hour (7-9, 16-19)."""
    d = d.copy()
    d["rush_hour"] = ((d["workingday"] == 1) & (d["hr"].isin(RUSH_HOURS))).astype(int)
    return d


mi_score = partial(mutual_info_regression, random_state=RANDOM_STATE)


def build_pipeline(model, engineered=True, select_k=15, exclude=()):
    """Week 2 pipeline with any final model.

    engineered=True  -> our features: zeros->missing, hr_sin/hr_cos, rush_hour, atemp dropped
    engineered=False -> cleaned raw features only (hr and atemp as they are)  [ablation]
    select_k=None    -> no SelectKBest step                                   [ablation]
    exclude          -> column names to leave out completely                  [ablation]
    """
    steps = [("merge_rare_weather", FunctionTransformer(merge_rare_weather))]
    if engineered:
        steps += [("zeros_to_missing", FunctionTransformer(zeros_to_missing)),
                  ("cyclical_hour", FunctionTransformer(add_cyclical_hour)),
                  ("rush_hour", FunctionTransformer(add_rush_hour))]
        num_cols = ["temp", "hum", "windspeed", "mnth", "weekday", "hr_sin", "hr_cos"]
        bin_cols = ["yr", "workingday", "holiday", "rush_hour"]
    else:
        num_cols = ["temp", "atemp", "hum", "windspeed", "mnth", "weekday", "hr"]
        bin_cols = ["yr", "workingday", "holiday"]
    cat_cols = ["season", "weathersit"]
    num_cols = [c for c in num_cols if c not in exclude]
    bin_cols = [c for c in bin_cols if c not in exclude]
    cat_cols = [c for c in cat_cols if c not in exclude]

    preprocess = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), num_cols),
        ("bin", SimpleImputer(strategy="most_frequent"), bin_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ], remainder="drop", sparse_threshold=0)
    steps.append(("preprocess", preprocess))
    if select_k is not None:
        steps.append(("select", SelectKBest(mi_score, k=select_k)))
    steps.append(("model", model))
    return Pipeline(steps)


def selected_feature_names(pipe):
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    if "select" in pipe.named_steps:
        names = names[pipe.named_steps["select"].get_support()]
    return [n.split("__", 1)[1] for n in names]
