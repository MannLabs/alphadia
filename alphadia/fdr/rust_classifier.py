"""FDR classifier computed in alphadia-search-rs."""

import logging
import warnings

import numpy as np
from alphadia_search_rs import (
    fdr_mlp_cross_fit,
    fdr_mlp_fit,
    fdr_mlp_predict,
    fdr_quantile_fit,
    fdr_quantile_transform,
)

from alphadia.fdr.classifiers import (
    _MIN_ROWS_FOR_QUANTILE_TRANSFORM,
    _N_QUANTILES,
    BATCH_SIZE_WITHOUT_HYPERPARAMETER_TUNING,
    Classifier,
    _get_scaled_training_params,
)

logger = logging.getLogger()


class RustMLPClassifier(Classifier):
    """Binary classifier for FDR estimation, computed in alphadia-search-rs.

    The network has the same layers, loss and optimizer as `BinaryClassifierLegacyNewBatching`.
    Every feature is mapped to a standard normal score before training.
    A second `fit` continues from the current parameters, as in the torch classifier.
    """

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        layers: list[int] | None = None,
        epochs: int = 10,
        batch_size: int = BATCH_SIZE_WITHOUT_HYPERPARAMETER_TUNING,
        learning_rate: float = 0.001,
        weight_decay: float = 0.00001,
        *,
        hyperparameter_tuning: bool = False,
        random_state: int | None = None,
    ):
        """Binary classifier for FDR estimation, computed in alphadia-search-rs.

        Parameters
        ----------
        layers : list[int], default=[128, 64, 32]
            Hidden layer sizes.

        epochs : int, default=10
            Number of passes over the training data.

        batch_size : int, default=BATCH_SIZE_WITHOUT_HYPERPARAMETER_TUNING
            Rows per optimizer step. Ignored if `hyperparameter_tuning` is True.

        learning_rate : float, default=0.001
            Adam learning rate.

        weight_decay : float, default=0.00001
            L2 penalty added to the gradient.

        hyperparameter_tuning : bool, default=False
            Scale batch size and learning rate with the number of rows, as the torch classifier does.

        random_state : int, optional
            Seed for the weight initialisation and the row order.

        """
        self.layers = [128, 64, 32] if layers is None else list(layers)
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.hyperparameter_tuning = hyperparameter_tuning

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
        if self.hyperparameter_tuning:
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

    def cross_fit_predict_proba(
        self,
        x: np.ndarray,
        y: np.ndarray,
        folds: np.ndarray,
        fit_rows: list[np.ndarray] | None = None,
    ) -> np.ndarray:
        """Predict the class probabilities of every row with a network that was fit without the fold of the row.

        alphadia-search-rs fits the feature transform and one network per fold, the folds in parallel. Every fold
        starts from new random weights and the same seed. The folds share the batch size, the learning rate and the
        choice of the feature transform, which follow from the fold with the fewest rows to fit on. This classifier
        itself is not fit.

        Parameters
        ----------
        x : np.ndarray, dtype=float
            Data of shape (n_samples, n_features).

        y : np.ndarray, dtype=int
            Target values of shape (n_samples,).

        folds : np.ndarray, dtype=int
            The fold of every row, counted from 0.

        fit_rows : list[np.ndarray], optional
            For each fold the rows its network is fit on, which must be rows of other folds. By default, all rows of
            the other folds.

        Returns
        -------
        y : np.ndarray, dtype=float
            Predicted class probabilities of shape (n_samples, n_classes).

        """
        x = np.ascontiguousarray(x, dtype=np.float32)
        y = np.ascontiguousarray(y, dtype=np.float32)
        seed = int(self._np_rng.integers(0, 2**31))

        if fit_rows is None:
            n_rows_to_fit = int((len(x) - np.bincount(folds)).min())
        else:
            n_rows_to_fit = min(len(rows) for rows in fit_rows)
            fit_rows = [np.ascontiguousarray(rows, dtype=np.int64) for rows in fit_rows]

        batch_size, learning_rate = self.batch_size, self.learning_rate
        if self.hyperparameter_tuning:
            batch_size, learning_rate = _get_scaled_training_params(x[:n_rows_to_fit])

        logit = fdr_mlp_cross_fit(
            x,
            y,
            np.ascontiguousarray(folds, dtype=np.int64),
            hidden_layers=self.layers,
            epochs=self.epochs,
            batch_size=int(batch_size),
            learning_rate=float(learning_rate),
            weight_decay=self.weight_decay,
            seed=seed,
            cosine_schedule=False,
            average_last_epoch=True,
            fit_rows=fit_rows,
            n_quantiles=_N_QUANTILES
            if self._has_rows_for_quantiles(n_rows_to_fit)
            else None,
            mid_rank_bounds=True,
        )
        return self._logit_to_proba(logit)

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
        return self._logit_to_proba(self._predict_logit(x))

    def to_state_dict(self) -> dict:
        """Raise NotImplementedError. RustMLPClassifier has no state dict."""
        raise NotImplementedError("RustMLPClassifier does not support state dicts.")

    def from_state_dict(self, state_dict: dict) -> None:
        """Raise NotImplementedError. RustMLPClassifier has no state dict."""
        raise NotImplementedError("RustMLPClassifier does not support state dicts.")

    @staticmethod
    def _logit_to_proba(logit: np.ndarray) -> np.ndarray:
        """Class probabilities of shape (n_samples, n_classes) from the output logits of the network."""
        # in float64, the sigmoid keeps the ranking of logits far beyond the point where float32 rounds to 1
        proba = 1 / (1 + np.exp(-logit.astype(np.float64)))
        return np.stack([1 - proba, proba], axis=1)

    @staticmethod
    def _has_rows_for_quantiles(n_rows: int) -> bool:
        """Whether `n_rows` rows suffice to fit the quantile feature transform. Otherwise the raw features are used."""
        if n_rows < _MIN_ROWS_FOR_QUANTILE_TRANSFORM:
            logger.warning(
                f"Only {n_rows:,} rows available for the quantile feature transform "
                f"(minimum {_MIN_ROWS_FOR_QUANTILE_TRANSFORM:,}), using the raw features instead."
            )
            return False
        return True

    def _fit_quantiles(self, x: np.ndarray, seed: int) -> np.ndarray | None:
        """Fit the quantiles of the feature transform, or return None to use the raw features."""
        if not self._has_rows_for_quantiles(len(x)):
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
