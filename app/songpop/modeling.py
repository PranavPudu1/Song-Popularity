"""Feature sets, preprocessing pipelines, models and nested artist-grouped cross-validation.

Same design as steps 7 to 9 of notebook/Song_Popularity_Predictor_Final.ipynb: the target is
log1p(streams), every preprocessing step lives inside a scikit-learn pipeline so it is
fitted on training folds only, and tuning happens in an inner grouped CV.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .data import AUDIO_COLS, CATEGORICAL_COLS, PLATFORM_COLS, RANDOM_STATE, RELEASE_COLS

FEATURE_SETS = {
    "A": {"label": "The song alone", "long": "Audio + release",
          "numeric": AUDIO_COLS + RELEASE_COLS, "log_numeric": [], "categorical": CATEGORICAL_COLS},
    "B": {"label": "Plus platform reach", "long": "Audio + release + platform reach",
          "numeric": AUDIO_COLS + RELEASE_COLS, "log_numeric": PLATFORM_COLS, "categorical": CATEGORICAL_COLS},
}
# Smaller subsets used only to show where the signal comes from.
SIGNAL_SETS = {
    "audio": {"label": "Audio only", "long": "Tempo, key, mode and the seven audio scores",
              "numeric": AUDIO_COLS, "log_numeric": [], "categorical": CATEGORICAL_COLS},
    "release": {"label": "Release only", "long": "Release year, release month, number of artists",
                "numeric": RELEASE_COLS, "log_numeric": [], "categorical": []},
    "platform": {"label": "Platform reach only", "long": "Playlist and chart counts on four platforms",
                 "numeric": [], "log_numeric": PLATFORM_COLS, "categorical": []},
}
ALL_SETS = {**FEATURE_SETS, **SIGNAL_SETS}

MODEL_ORDER = ["Mean baseline", "Linear regression", "Ridge", "Random forest", "Gradient boosting"]
TUNED = {"Ridge", "Random forest", "Gradient boosting"}
PARAM_GRIDS = {
    "Ridge": {"model__alpha": [0.01, 0.1, 1, 10, 100, 1000]},
    "Random forest": {"model__max_depth": [None, 8], "model__min_samples_leaf": [1, 5, 15],
                      "model__max_features": [0.5, 1.0]},
    "Gradient boosting": {"model__learning_rate": [0.03, 0.1], "model__max_depth": [3, None],
                          "model__min_samples_leaf": [10, 30]},
}


def input_columns(fs: dict) -> list[str]:
    return fs["numeric"] + fs["log_numeric"] + fs["categorical"]


def make_preprocessor(fs: dict) -> ColumnTransformer:
    parts = []
    if fs["numeric"]:
        parts.append(("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                                       ("scale", StandardScaler())]), fs["numeric"]))
    if fs["categorical"]:
        parts.append(("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
                                       ("onehot", OneHotEncoder(handle_unknown="ignore"))]), fs["categorical"]))
    if fs["log_numeric"]:
        parts.append(("platform", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                                            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                                            ("scale", StandardScaler())]), fs["log_numeric"]))
    return ColumnTransformer(parts)


def _estimator(name: str):
    if name == "Mean baseline":
        return DummyRegressor(strategy="mean")
    if name == "Linear regression":
        return LinearRegression()
    if name == "Ridge":
        return Ridge()
    if name == "Random forest":
        return RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    if name == "Gradient boosting":
        return HistGradientBoostingRegressor(random_state=RANDOM_STATE)
    raise KeyError(name)


def make_pipeline(fs: dict, name: str, params: dict | None = None) -> Pipeline:
    pipe = Pipeline([("pre", make_preprocessor(fs)), ("model", _estimator(name))])
    if params:
        pipe.set_params(**{f"model__{k}": v for k, v in params.items()})
    return pipe


def make_model(fs: dict, name: str):
    """A fresh, unfitted model. Tuned models are wrapped in an inner 3-fold grouped grid search."""
    pipe = make_pipeline(fs, name)
    if name not in TUNED:
        return pipe
    return GridSearchCV(pipe, PARAM_GRIDS[name], cv=GroupKFold(n_splits=3),
                        scoring="neg_root_mean_squared_error",
                        n_jobs=1 if name == "Random forest" else -1)


def fit_model(model, X, y, groups):
    if isinstance(model, GridSearchCV):
        model.fit(X, y, groups=groups)
        params = {k.replace("model__", ""): v for k, v in model.best_params_.items()}
        return model.best_estimator_, params, float(-model.best_score_)
    model.fit(X, y)
    return model, {}, None


def predict_log(estimator, X) -> np.ndarray:
    """Predict log1p(streams), clipped at 0 so the stream count can never be negative."""
    return np.clip(estimator.predict(X), 0, None)


def metrics(y_true_log, y_pred_log) -> dict:
    y_true_log = np.asarray(y_true_log, dtype=float)
    y_pred_log = np.asarray(y_pred_log, dtype=float)
    true_s, pred_s = np.expm1(y_true_log), np.expm1(y_pred_log)
    resid = y_true_log - y_pred_log
    constant = np.allclose(y_pred_log, y_pred_log[0])
    mse = float(mean_squared_error(y_true_log, y_pred_log))
    return {
        "n": int(len(y_true_log)),
        "rmse_log": float(np.sqrt(mse)),
        "mse_log": mse,
        "mae_log": float(mean_absolute_error(y_true_log, y_pred_log)),
        "r2_log": float(r2_score(y_true_log, y_pred_log)),
        "pearson_log": None if constant else float(stats.pearsonr(y_true_log, y_pred_log)[0]),
        "spearman": None if constant else float(stats.spearmanr(y_true_log, y_pred_log)[0]),
        "mae_streams": float(mean_absolute_error(true_s, pred_s)),
        "rmse_streams": float(np.sqrt(mean_squared_error(true_s, pred_s))),
        "within_2x": float(np.mean(np.abs(resid) <= np.log(2))),
        "within_3x": float(np.mean(np.abs(resid) <= np.log(3))),
        "typical_factor": float(np.exp(np.median(np.abs(resid)))),
    }


def outer_folds(dev: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    y = np.log1p(dev["streams"].values)
    return list(GroupKFold(n_splits=5).split(dev, y, dev["group"].values))


def nested_cv(dev: pd.DataFrame, fs: dict, name: str, folds) -> dict:
    """Nested grouped CV for one model on one feature set.

    Returns per-fold metrics, out-of-fold log predictions (aligned with dev rows), the
    hyperparameters picked in each outer fold, and the fitted fold estimators.
    """
    y = np.log1p(dev["streams"].values)
    groups = dev["group"].values
    X = dev[input_columns(fs)] if input_columns(fs) else dev
    oof = np.full(len(dev), np.nan)
    fold_metrics, fold_params, estimators = [], [], []
    for k, (tr, va) in enumerate(folds):
        est, params, inner = fit_model(make_model(fs, name), X.iloc[tr], y[tr], groups[tr])
        raw = est.predict(X.iloc[va])
        oof[va] = np.clip(raw, 0, None)
        m = metrics(y[va], oof[va])
        m.update({"fold": k, "n_clipped_negative": int((raw < 0).sum())})
        fold_metrics.append(m)
        fold_params.append({"fold": k, **params, **({"inner_cv_rmse": inner} if inner is not None else {})})
        estimators.append(est)
    return {"fold_metrics": fold_metrics, "oof": oof, "fold_params": fold_params, "estimators": estimators}


def summarize(fold_metrics: list[dict]) -> dict:
    out = {}
    for key in ["rmse_log", "mse_log", "mae_log", "r2_log", "pearson_log", "spearman", "mae_streams",
                "within_2x", "within_3x"]:
        vals = [m[key] for m in fold_metrics if m[key] is not None]
        out[key] = {"mean": float(np.mean(vals)) if vals else None,
                    "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                    "folds": [m[key] for m in fold_metrics]}
    out["n_clipped_negative"] = int(sum(m["n_clipped_negative"] for m in fold_metrics))
    return out


def cv_rmse_fixed(dev: pd.DataFrame, columns: dict, name: str, params: dict, folds) -> float:
    """Mean outer-fold RMSE (log) for a model with fixed hyperparameters on the given columns."""
    y = np.log1p(dev["streams"].values)
    X = dev[input_columns(columns)]
    scores = []
    for tr, va in folds:
        est = make_pipeline(columns, name, params).fit(X.iloc[tr], y[tr])
        scores.append(np.sqrt(mean_squared_error(y[va], predict_log(est, X.iloc[va]))))
    return float(np.mean(scores))
