"""FDR classifier computed in alphadia-search-rs."""

import logging

import numpy as np
from alphadia_search_rs import (
    fdr_mlp_cross_fit,
    fdr_quantile_fit,
    fdr_quantile_transform,
)

from alphadia.fdr.classifiers import (
    _MIN_ROWS_FOR_QUANTILE_TRANSFORM,
    _N_QUANTILES,
    BATCH_SIZE_WITHOUT_HYPERPARAMETER_TUNING,
    _get_scaled_training_params,
)

logger = logging.getLogger()


class RustMLPClassifier:
    """Cross-fitted binary classifier for FDR estimation, computed in alphadia-search-rs.

    It has one network per fold, with the same layers, loss and optimizer as `BinaryClassifierLegacyNewBatching`.
    Every feature is mapped to a standard normal score before training.
    A second `cross_fit` continues from the current parameters, as in the torch classifier.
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

        self._params: np.ndarray | None = None
        self._np_rng = np.random.default_rng(seed=random_state)

    def cross_fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        folds: np.ndarray,
        n_folds: int,
        fit_mask: np.ndarray,
    ) -> np.ndarray:
        """Fit one network per fold on the rows of the other folds, and return the decoy probability of every row.

        The probability of a row comes from the network of its fold. With one fold, one network is fit on the rows of
        `fit_mask` and scores all rows.
        The rows must keep their folds from call to call, because the networks are trained further.

        Parameters
        ----------
        x : np.ndarray, dtype=float
            Data of shape (n_samples, n_features).

        y : np.ndarray, dtype=int
            Target values of shape (n_samples,).

        folds : np.ndarray, dtype=int
            The fold of every row, from `alphadia_search_rs.fdr_cross_fit_folds`.

        n_folds : int
            The number of folds.

        fit_mask : np.ndarray, dtype=bool
            The rows to fit on.

        Returns
        -------
        proba : np.ndarray, dtype=float
            Decoy probabilities of shape (n_samples,).

        """
        x = np.ascontiguousarray(x, dtype=np.float32)
        seed = int(self._np_rng.integers(0, 2**31))
        x = self._transform_features(x, fit_mask, seed)

        batch_size, learning_rate = self.batch_size, self.learning_rate
        if self.hyperparameter_tuning:
            share_to_fit = 1 if n_folds == 1 else 1 - 1 / n_folds
            batch_size, learning_rate = _get_scaled_training_params(
                x[: int(fit_mask.sum() * share_to_fit)]
            )

        logit, self._params = fdr_mlp_cross_fit(
            x,
            np.ascontiguousarray(y, dtype=np.float32),
            folds,
            n_folds,
            fit_mask,
            hidden_layers=self.layers,
            epochs=self.epochs,
            batch_size=int(batch_size),
            learning_rate=float(learning_rate),
            weight_decay=self.weight_decay,
            seed=seed,
            params=self._params,
            cosine_schedule=False,
            average_last_epoch=True,
        )
        # in float64, the sigmoid keeps the ranking of logits far beyond the point where float32 rounds to 1
        return 1 / (1 + np.exp(-logit.astype(np.float64)))

    def reset(self) -> None:
        """Set the classifier back to an unfitted state. The next fit starts from new random weights."""
        self._params = None

    @staticmethod
    def _transform_features(
        x: np.ndarray, fit_mask: np.ndarray, seed: int
    ) -> np.ndarray:
        """Map every feature to a standard normal score, by its quantiles in the rows to fit on.

        The transform does not use the labels, so all folds share it. Returns x if there are too few rows to fit on.
        """
        n_rows = int(fit_mask.sum())
        if n_rows < _MIN_ROWS_FOR_QUANTILE_TRANSFORM:
            logger.warning(
                f"Only {n_rows:,} rows available for the quantile feature transform "
                f"(minimum {_MIN_ROWS_FOR_QUANTILE_TRANSFORM:,}), using the raw features instead."
            )
            return x
        quantiles = fdr_quantile_fit(x[fit_mask], n_quantiles=_N_QUANTILES, seed=seed)
        return fdr_quantile_transform(x, quantiles, mid_rank_bounds=True)
