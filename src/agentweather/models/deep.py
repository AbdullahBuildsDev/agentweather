"""Deep-learning model for the family comparison: a multilayer perceptron.

A small feed-forward neural network built as a scikit-learn pipeline, so it uses the same
leakage-safe imputation and scaling as the linear model and the same ``fit``/``predict``
interface as every other candidate. It represents the deep-learning family in the
evaluation; the production champion is still chosen by the promotion gate.
"""

from __future__ import annotations

from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from agentweather.config import settings


def build_models() -> dict[str, Pipeline]:
    """The deep-learning candidates, keyed by name."""
    mlp = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=1e-3,
            learning_rate_init=1e-3,
            max_iter=300,
            early_stopping=True,
            n_iter_no_change=10,
            random_state=settings.RANDOM_STATE,
        )),
    ])
    return {"mlp": mlp}
