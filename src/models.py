from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm

from src import config
from src.features import SMOOTH_BANDWIDTHS, add_transforms, smooth_col

LOG = logging.getLogger("models")

MU_FLOOR = 1e-6
ALPHA_MIN = 1e-6
GLM_NUMERIC = ["log_exp_rate", "log1p_lag1", "log1p_lag3", "log1p_lag12",
               "log1p_nbr_lag1", "mag_lag1"]
LGBM_FEATURES = ["exp_rate", "lag1", "lag3", "lag12", "nbr_lag1", "mag_lag1",
                 "lat_c", "lon_c", "zone"]
MIN_ROWS_PER_ZONE = 200

def baseline_static(df: pd.DataFrame) -> np.ndarray:
    return np.maximum(df["static_rate"].to_numpy(float), MU_FLOOR)


def baseline_expanding(df: pd.DataFrame) -> np.ndarray:
    return np.maximum(df["exp_rate"].to_numpy(float), MU_FLOOR)

SMOOTH_WEIGHTS = (0.25, 0.5, 0.75, 1.0)


def baseline_smoothed(df: pd.DataFrame, col: str, weight: float) -> np.ndarray:
    mu = (1.0 - weight) * df["exp_rate"].to_numpy(float) + weight * df[col].to_numpy(float)
    return np.maximum(mu, MU_FLOOR)


def select_smoothing(valid: pd.DataFrame, bandwidths=SMOOTH_BANDWIDTHS,
                     weights=SMOOTH_WEIGHTS) -> dict:
    from scipy.stats import poisson
    y = valid["y"].to_numpy(float)
    rows = []
    for h in bandwidths:
        for w in weights:
            mu = baseline_smoothed(valid, smooth_col(h), w)
            rows.append({"bandwidth": float(h), "weight": float(w), "col": smooth_col(h),
                         "poisson_loglik": float(poisson.logpmf(y, mu).mean())})
    exp_ll = float(poisson.logpmf(y, baseline_expanding(valid)).mean())
    best = max(rows, key=lambda r: r["poisson_loglik"])
    LOG.info("Smoothing selected: h=%.1f cells, weight=%.2f", best["bandwidth"], best["weight"])
    return {"best": best, "expanding_poisson_loglik": exp_ll, "table": rows}

def estimate_alpha(y: np.ndarray, mu: np.ndarray) -> float:
    y = np.asarray(y, float)
    mu = np.maximum(np.asarray(mu, float), MU_FLOOR)
    z = ((y - mu) ** 2 - y) / mu
    alpha = float(np.sum(mu * z) / np.sum(mu ** 2))
    return max(alpha, ALPHA_MIN)

def choose_zone_levels(train: pd.DataFrame) -> list[int]:
    counts = train["zone"].value_counts()
    return sorted(int(z) for z, n in counts.items() if z > 0 and n >= MIN_ROWS_PER_ZONE)


def _glm_dummy_levels(train: pd.DataFrame, zone_levels: list[int]) -> list[int]:
    levels = list(zone_levels)
    if levels and train["zone"].isin(levels).all():
        largest = train["zone"].value_counts().idxmax()
        levels = [z for z in levels if z != largest]
    return levels


def design_matrix(df: pd.DataFrame, zone_levels: list[int]) -> pd.DataFrame:
    d = add_transforms(df)
    X = d[GLM_NUMERIC].copy()
    X.insert(0, "const", 1.0)
    for z in zone_levels:
        X[f"zone_{z}"] = (d["zone"] == z).astype(float)
    return X


@dataclass
class GLMModel:
    params: pd.Series
    bse: pd.Series
    alpha: float
    zone_levels: list[int]
    n_iter: int

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = design_matrix(df, self.zone_levels)[self.params.index]
        return np.maximum(np.exp(X.to_numpy(float) @ self.params.to_numpy(float)), MU_FLOOR)

    def coef_table(self) -> list[dict]:
        z = self.params / self.bse
        return [{"term": k, "coef": float(self.params[k]), "se": float(self.bse[k]),
                 "z": float(z[k]), "rate_ratio": float(np.exp(self.params[k]))}
                for k in self.params.index]


def fit_nb_glm(train: pd.DataFrame, zone_levels: list[int], n_iter: int = 3) -> GLMModel:
    zone_levels = _glm_dummy_levels(train, zone_levels)
    X = design_matrix(train, zone_levels)
    y = train["y"].to_numpy(float)
    groups = train["t"].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sm.GLM(y, X, family=sm.families.Poisson()).fit()
        alpha = estimate_alpha(y, res.fittedvalues)
        for _ in range(n_iter):
            fam = sm.families.NegativeBinomial(alpha=alpha)
            res = sm.GLM(y, X, family=fam).fit(cov_type="cluster", cov_kwds={"groups": groups})
            alpha = estimate_alpha(y, res.fittedvalues)
    LOG.info("NB GLM fitted: alpha=%.3f, %d terms", alpha, len(res.params))
    return GLMModel(params=pd.Series(np.asarray(res.params), index=X.columns),
                    bse=pd.Series(np.asarray(res.bse), index=X.columns),
                    alpha=alpha, zone_levels=list(zone_levels), n_iter=n_iter)
    
LGBM_PARAMS = {
    "objective": "poisson", "metric": "poisson", "learning_rate": 0.03, "num_leaves": 8,
    "min_data_in_leaf": 200, "feature_fraction": 0.8, "bagging_fraction": 0.8,
    "bagging_freq": 1, "lambda_l2": 10.0, "verbose": -1, "deterministic": True,
    "force_row_wise": True, "num_threads": 2,
}


def lgbm_matrix(df: pd.DataFrame, zone_levels: list[int]) -> pd.DataFrame:
    X = df[LGBM_FEATURES].copy()
    X["zone"] = pd.Categorical(X["zone"].where(X["zone"].isin(zone_levels), 0),
                               categories=[0] + list(zone_levels))
    return X


@dataclass
class LGBMModel:
    booster: lgb.Booster
    zone_levels: list[int]
    best_iteration: int

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        mu = self.booster.predict(lgbm_matrix(df, self.zone_levels),
                                  num_iteration=self.best_iteration)
        return np.maximum(np.asarray(mu, float), MU_FLOOR)

    def importance(self) -> list[dict]:
        gain = self.booster.feature_importance(importance_type="gain")
        total = float(gain.sum()) or 1.0
        rows = [{"feature": f, "gain_share": float(g / total)}
                for f, g in zip(self.booster.feature_name(), gain)]
        return sorted(rows, key=lambda r: -r["gain_share"])


def fit_lgbm(train: pd.DataFrame, zone_levels: list[int], valid: pd.DataFrame | None = None,
             n_rounds: int | None = None, seed: int = config.RANDOM_SEED,
             max_rounds: int = 2000, patience: int = 100) -> LGBMModel:
    params = dict(LGBM_PARAMS, seed=seed)
    dtrain = lgb.Dataset(lgbm_matrix(train, zone_levels), label=train["y"].to_numpy(float))
    if valid is not None:
        dvalid = lgb.Dataset(lgbm_matrix(valid, zone_levels), label=valid["y"].to_numpy(float),
                             reference=dtrain)
        booster = lgb.train(params, dtrain, num_boost_round=max_rounds, valid_sets=[dvalid],
                            callbacks=[lgb.early_stopping(patience, verbose=False)])
        best = int(booster.best_iteration or booster.current_iteration())
    else:
        if not n_rounds:
            raise ValueError("n_rounds is required when no validation set is given")
        booster = lgb.train(params, dtrain, num_boost_round=int(n_rounds))
        best = int(n_rounds)
    LOG.info("LightGBM fitted: %d rounds", best)
    return LGBMModel(booster=booster, zone_levels=list(zone_levels), best_iteration=best)