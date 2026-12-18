"""Classical regression models built as scikit-learn pipelines.

Each pipeline imputes residual NaNs with a median and, for the linear model, scales
features. Both steps are fitted inside the pipeline on the training split only, so
nothing from the hold-out period leaks into fitting.
"""

from __future__ import annotations

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from agentweather.config import settings


def build_models() -> dict[str, Pipeline]:
    ridge = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", Ridge(alpha=1.0, random_state=settings.RANDOM_STATE)),
    ])
    forest = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=120,
            max_depth=18,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=settings.RANDOM_STATE,
        )),
    ])
    return {"ridge": ridge, "random_forest": forest}
