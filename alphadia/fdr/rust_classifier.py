"""FDR classifier computed in alphadia-search-rs."""

import logging
import warnings

import numpy as np
from alphadia_search_rs import (
    fdr_mlp_fit,
    fdr_mlp_predict,
    fdr_quantile_fit,
    fdr_quantile_transform,
)

from alphadia.fdr.classifiers import Classifier

logger = logging.getLogger()

_N_QUANTILES = 1001

# Below this number of training rows the empirical quantiles are too coarse to be
# a better input than the raw features.
_MIN_ROWS_FOR_QUANTILE_TRANSFORM = 2000


def _get_scaled_training_params(
    x: np.ndarray,
    base_lr: float = 0.001,
    max_batch: int = 4096,
    min_batch: int = 128,
) -> tuple[int, float]:
    """Scale batch size and learning rate with the number of rows, as the torch classifier does.

    The batch size scales linearly between `min_batch` and `max_batch` up to 1 M rows. The learning rate
    scales with the square root of the batch size.
    """
    n_samples = len(x)
    if n_samples >= 1_000_000:  # noqa: PLR2004
        return max_batch, base_lr

    batch_size = int(np.clip((n_samples / 1_000_000) * max_batch, min_batch, max_batch))
    learning_rate = base_lr * np.sqrt(batch_size / max_batch)
    return batch_size, learning_rate


class RustMLPClassifier(Classifier):
    """Binary classifier for FDR estimation, computed in alphadia-search-rs.

    Fully connected ReLU layers with one output logit, BCE-with-logits loss and Adam, as in
    `BinaryClassifierLegacyNewBatching`, without batch norm and dropout. The feature transform and the
    training run in Rust on the alphadia-search-rs thread pool.

    The training is fixed:
    - Every feature is mapped to a standard normal score with a quantile transform. Ties at the lowest or
      highest quantile (e.g. a feature that is 0 in most rows) go to the middle of their tie group, as for
      every other tie group.
    - The learning rate is constant.
    - Prediction uses the mean of the parameters over the minibatches of the last epoch.

    A second `fit` continues from the current parameters, as in the torch classifier. The classifier
    deep-copies like a plain Python object. It does not support state dicts.
    """

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        layers: list[int] | None = None,
        epochs: int = 10,
        batch_size: int = 5000,
        learning_rate: float = 0.001,
        weight_decay: float = 0.00001,
        *,
        experimental_hyperparameter_tuning: bool = False,
        random_state: int | None = None,
    ):
        """Binary classifier for FDR estimation, computed in alphadia-search-rs.

        Parameters
        ----------
        layers : list[int], default=[128, 64, 32]
            Hidden layer sizes.

        epochs : int, default=10
            Number of passes over the training data.

        batch_size : int, default=5000
            Rows per optimizer step.

        learning_rate : float, default=0.001
            Adam learning rate.

        weight_decay : float, default=0.00001
            L2 penalty added to the gradient.

        experimental_hyperparameter_tuning : bool, default=False
            Scale batch size and learning rate with the number of rows, as the torch classifier does.

        random_state : int, optional
            Seed for the weight initialisation and the row order.

        """
        self.layers = [128, 64, 32] if layers is None else list(layers)
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.experimental_hyperparameter_tuning = experimental_hyperparameter_tuning

        self.input_dim: int | None = None
        self._params: np.ndarray | None = None
        self._quantiles: np.ndarray | None = None
        self._np_rng = np.random.default_rng(seed=random_state)

    @property
    def fitted(self) -> bool:
        """Return whether the classifier has been fitted."""
        return self._params is not None

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        """Fit the classifier to the data.

        Parameters
        ----------
        x : np.ndarray, dtype=float
            Training data of shape (n_samples, n_features).

        y : np.ndarray, dtype=int
            Target values of shape (n_samples,) or (n_samples, n_classes).

        """
        x = np.ascontiguousarray(x, dtype=np.float32)
        if y.ndim == 2:  # noqa: PLR2004
            y = y[:, 1]
        y = np.ascontiguousarray(y, dtype=np.float32)
        seed = int(self._np_rng.integers(0, 2**31))

        quantiles = self._fit_quantiles(x, seed)
        x = self._transform_features(x, quantiles)

        batch_size, learning_rate = self.batch_size, self.learning_rate
        if self.experimental_hyperparameter_tuning:
            batch_size, learning_rate = _get_scaled_training_params(x)

        params = self._params
        if params is not None and self.input_dim != x.shape[1]:
            warnings.warn(
                "Input dimension of network has changed. Network has been reinitialized."
            )
            params = None

        params = fdr_mlp_fit(
            x,
            y,
            hidden_layers=self.layers,
            epochs=self.epochs,
            batch_size=int(batch_size),
            learning_rate=float(learning_rate),
            weight_decay=self.weight_decay,
            seed=seed,
            params=params,
            cosine_schedule=False,
            average_last_epoch=True,
        )
        # the transform and the network change together, so a failed fit leaves the classifier unchanged
        self._quantiles, self._params, self.input_dim = quantiles, params, x.shape[1]

    def reset(self) -> None:
        """Set the classifier back to an unfitted state. The next fit starts from new random weights."""
        self._params = None
        self._quantiles = None

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict the class of the data.

        Parameters
        ----------
        x : np.ndarray, dtype=float
            Data of shape (n_samples, n_features).

        Returns
        -------
        y : np.ndarray, dtype=int
            Predicted class of shape (n_samples,).

        """
        return (self._predict_logit(x) > 0).astype(int)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Predict the class probabilities of the data.

        Parameters
        ----------
        x : np.ndarray, dtype=float
            Data of shape (n_samples, n_features).

        Returns
        -------
        y : np.ndarray, dtype=float
            Predicted class probabilities of shape (n_samples, n_classes).

        """
        logit = self._predict_logit(x).astype(np.float64)
        # in float64, the sigmoid keeps the ranking of logits far beyond the point where float32 rounds to 1
        proba = 1 / (1 + np.exp(-logit))
        return np.stack([1 - proba, proba], axis=1)

    def to_state_dict(self) -> dict:
        """Not supported: the classifier is not saved to a state dict."""
        raise NotImplementedError("RustMLPClassifier does not support state dicts.")

    def from_state_dict(self, state_dict: dict) -> None:
        """Not supported: the classifier is not loaded from a state dict."""
        raise NotImplementedError("RustMLPClassifier does not support state dicts.")

    def _fit_quantiles(self, x: np.ndarray, seed: int) -> np.ndarray | None:
        """Fit the quantiles of the feature transform, or return None to use the raw features."""
        if len(x) < _MIN_ROWS_FOR_QUANTILE_TRANSFORM:
            logger.warning(
                f"Only {len(x):,} rows available for the quantile feature transform "
                f"(minimum {_MIN_ROWS_FOR_QUANTILE_TRANSFORM:,}), using the raw features instead."
            )
            return None
        return fdr_quantile_fit(x, n_quantiles=_N_QUANTILES, seed=seed)

    @staticmethod
    def _transform_features(x: np.ndarray, quantiles: np.ndarray | None) -> np.ndarray:
        """Map every feature to a standard normal score with `quantiles`, or return x if `quantiles` is None."""
        if quantiles is None:
            return x
        return fdr_quantile_transform(x, quantiles, mid_rank_bounds=True)

    def _predict_logit(self, x: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise ValueError("Classifier has not been fitted yet.")
        if x.ndim != 2 or x.shape[1] != self.input_dim:  # noqa: PLR2004
            raise ValueError(
                f"Input data must have shape (n_samples, {self.input_dim}), got {x.shape}."
            )
        x = self._transform_features(
            np.ascontiguousarray(x, dtype=np.float32), self._quantiles
        )
        return fdr_mlp_predict(x, hidden_layers=self.layers, params=self._params)
