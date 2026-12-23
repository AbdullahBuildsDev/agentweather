"""Deep-learning model for the family comparison: a multilayer perceptron.

A small feed-forward network behind the same leakage-safe imputation and scaling as the
linear model, with the same ``fit``/``predict`` interface as every other candidate. It
represents the deep-learning family in the evaluation; the production champion is still
chosen by the promotion gate.

scikit-learn's built-in early stopping holds out a random slice of the training rows. For
hourly weather data that puts validation hours between training hours, so the stopping
point is picked on neighbours of what the net trained on. ``ChronologicalMLP`` trains one
epoch at a time and stops on the newest slice of the training rows instead, keeping the
best weights.
"""

from __future__ import annotations

import copy

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from agentweather.config import settings


def validation_split(n_rows: int, fraction: float) -> int:
    """Index where the chronological validation slice starts (the last ``fraction`` of rows)."""
    n_val = max(round(n_rows * fraction), 1)
    return max(n_rows - n_val, 1)


class ChronologicalMLP(BaseEstimator, RegressorMixin):
    """An MLP regressor with early stopping on the most recent rows of the training data.

    Rows must be in time order, as every training frame in this project is. The last
    ``validation_fraction`` of them is held out for stopping and never trained on.
    """

    def __init__(self, hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=1e-3,
                 max_epochs=200, patience=10, validation_fraction=0.1, random_state=None):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state

    def fit(self, X, y):
        x = np.asarray(X, dtype="float64")
        target = np.asarray(y, dtype="float64")
        split = validation_split(len(x), self.validation_fraction)
        x_train, y_train, x_val, y_val = x[:split], target[:split], x[split:], target[split:]

        net = MLPRegressor(hidden_layer_sizes=self.hidden_layer_sizes, alpha=self.alpha,
                           learning_rate_init=self.learning_rate_init,
                           random_state=self.random_state)
        best_error, best_weights, best_epoch, waited = np.inf, None, 0, 0
        epochs_run = 0
        for epoch in range(1, self.max_epochs + 1):
            net.partial_fit(x_train, y_train)
            epochs_run = epoch
            error = float(np.mean((y_val - net.predict(x_val)) ** 2))
            if error < best_error - 1e-9:
                best_error, best_epoch, waited = error, epoch, 0
                best_weights = (copy.deepcopy(net.coefs_), copy.deepcopy(net.intercepts_))
            else:
                waited += 1
                if waited >= self.patience:
                    break
        net.coefs_, net.intercepts_ = best_weights

        self.net_ = net
        self.n_train_rows_ = int(split)
        self.validation_size_ = int(len(x) - split)
        self.best_epoch_ = best_epoch
        self.n_epochs_ = epochs_run
        self.best_val_rmse_ = float(np.sqrt(best_error))
        return self

    def predict(self, X):
        return self.net_.predict(np.asarray(X, dtype="float64"))


def build_models() -> dict[str, Pipeline]:
    """The deep-learning candidates, keyed by name."""
    mlp = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", ChronologicalMLP(random_state=settings.RANDOM_STATE)),
    ])
    return {"mlp": mlp}
