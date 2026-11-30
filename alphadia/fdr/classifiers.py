"""Classifier module for FDR estimation."""

import logging
import os
import warnings
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import QuantileTransformer
from torch import nn, optim
from tqdm import tqdm

from alphadia.constants.keys import FeatureTransform
from alphadia.fdr.utils import manage_torch_threads, train_test_split_indices

logger = logging.getLogger()

_N_QUANTILES = 1001

# Below this number of training rows the empirical quantiles are too coarse to be
# a better input than the raw features.
_MIN_ROWS_FOR_QUANTILE_TRANSFORM = 2000

# The quantile transform treats every feature on its own, so the features are split into this many blocks at most and
# the blocks are fitted and transformed in threads. The result is identical to a single call. On the 9 M candidates and
# 175 features of a final search, the single call took about 7 of the 10 minutes of the FDR step.
_MAX_QUANTILE_TRANSFORM_THREADS = 16

# Set in a worker process that fits one of several classifiers at the same time (`fdr._run_fits`): the workers share
# the CPUs of the job, so each keeps to its share.
_quantile_transform_thread_limit: int | None = None


def set_quantile_transform_threads(limit: int | None) -> None:
    """Limit the threads of the quantile transform in this process, None for no limit beyond the CPUs available."""
    global _quantile_transform_thread_limit  # noqa: PLW0603
    _quantile_transform_thread_limit = limit


def _available_cpu_count() -> int:
    """Number of CPUs this process may use, which on a cluster is less than the number of CPUs of the node."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _feature_blocks(n_features: int) -> list[np.ndarray]:
    """Split the feature indices into one contiguous block per thread of the quantile transform."""
    n_blocks = max(
        1,
        min(
            _MAX_QUANTILE_TRANSFORM_THREADS,
            _available_cpu_count(),
            n_features,
            _quantile_transform_thread_limit or n_features,
        ),
    )
    return np.array_split(np.arange(n_features), n_blocks)


def _fit_quantile_transformer(x: np.ndarray) -> QuantileTransformer:
    """Fit a QuantileTransformer on all rows, the features in blocks in threads.

    Without subsampling the quantiles of a feature depend on that feature alone, so they equal those of one fit on
    all features.
    """
    blocks = _feature_blocks(x.shape[1])

    def fit_block(block: np.ndarray) -> QuantileTransformer:
        return QuantileTransformer(
            n_quantiles=_N_QUANTILES, output_distribution="normal", subsample=None
        ).fit(x[:, block])

    with ThreadPoolExecutor(len(blocks)) as executor:
        block_transformers = list(executor.map(fit_block, blocks))

    transformer = block_transformers[0]
    transformer.quantiles_ = np.concatenate(
        [block_transformer.quantiles_ for block_transformer in block_transformers],
        axis=1,
    )
    transformer.n_features_in_ = x.shape[1]
    return transformer


def _quantile_transform(transformer: QuantileTransformer, x: np.ndarray) -> np.ndarray:
    """Apply a fitted QuantileTransformer, the features in blocks in threads. Identical to `transformer.transform(x)`."""
    blocks = _feature_blocks(x.shape[1])
    if len(blocks) == 1:
        return transformer.transform(x)

    def transform_block(block: np.ndarray) -> np.ndarray:
        block_transformer = copy(transformer)
        block_transformer.quantiles_ = transformer.quantiles_[:, block]
        block_transformer.n_features_in_ = len(block)
        return block_transformer.transform(x[:, block])

    with ThreadPoolExecutor(len(blocks)) as executor:
        return np.concatenate(list(executor.map(transform_block, blocks)), axis=1)


# Rows predicted at once. A forward pass over all rows at once holds the activations of every
# layer for every row, gigabytes for the 10 M+ rows of a final search.
# TODO: find optimal value for this
_PREDICT_ROWS_CHUNK_SIZE = 250_000


class Classifier(ABC):
    """Abstract base class for classifiers.

    Attributes
    ----------
    fitted : bool
        Whether the classifier has been fitted.

    """

    @property
    @abstractmethod
    def fitted(self) -> bool:
        """Return whether the classifier has been fitted."""

    @abstractmethod
    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        """Fit the classifier to the data.

        Parameters
        ----------
        x : np.ndarray, dtype=float
            Training data of shape (n_samples, n_features).

        y : np.ndarray, dtype=int
            Target values of shape (n_samples,) or (n_samples, n_classes).

        """

    @abstractmethod
    def reset(self) -> None:
        """Set the classifier back to an unfitted state."""

    def reseed(self, seed: int) -> None:  # noqa: B027 # a classifier without random numbers has nothing to do
        """Start the random numbers of the next fit from `seed`.

        Lets several copies of a classifier be fitted independently of each other and of the order they run in.
        """

    def fit_feature_transform(self, x: np.ndarray) -> object | None:  # noqa: ARG002, B027
        """Return the feature transform this classifier would fit on the training data `x`, None if it has none.

        Copies of a classifier that are trained on the same rows fit the same transform, so it is fitted once and
        handed to each of them with `use_feature_transform`.
        """
        return None

    def use_feature_transform(self, transform: object | None) -> None:  # noqa: B027
        """Let the next fit take `transform` (from `fit_feature_transform` on the same rows) instead of fitting it."""

    @abstractmethod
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

    @abstractmethod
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

    @abstractmethod
    def to_state_dict(self) -> dict:
        """Return a state dict of the classifier.

        Returns
        -------
        state_dict : dict
            State dict of the classifier.

        """

    @abstractmethod
    def from_state_dict(self, state_dict: dict) -> None:
        """Load a state dict of the classifier.

        Parameters
        ----------
        state_dict : dict
            State dict of the classifier.

        """


def _get_scaled_training_params(
    df: pd.DataFrame | np.ndarray,
    base_lr: float = 0.001,
    max_batch: int = 4096,
    min_batch: int = 128,
) -> tuple[int, float]:
    """Scale batch size and learning rate based on dataframe size using square root relationship.

    Parameters
    ----------
    df : pd.DataFrame | np.ndarray
        Input dataframe or array
    base_lr : float, optional
        Base learning rate for 1024 batch size, defaults to 0.01
    max_batch : int, optional
        Maximum batch size (1024 for >= 1M samples), defaults to 1024
    min_batch : int, optional
        Minimum batch size, defaults to 128

    Returns
    -------
    tuple(int, float)
        (batch_size, learning_rate)

    """
    n_samples = len(df)

    # For >= 1M samples, use max batch size
    if n_samples >= 1_000_000:  # noqa: PLR2004
        return max_batch, base_lr

    # Calculate scaled batch size (linear scaling between min and max)
    batch_size = int(np.clip((n_samples / 1_000_000) * max_batch, min_batch, max_batch))

    # Scale learning rate using square root relationship
    # sqrt(batch_size) / sqrt(max_batch) = scaled_lr / base_lr
    learning_rate = base_lr * np.sqrt(batch_size / max_batch)

    return batch_size, learning_rate


class BinaryClassifierLegacyNewBatching(Classifier):
    """Binary Classifier using a feed forward neural network."""

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        input_dim: int = 10,
        test_size: float = 0.2,
        batch_size: int = 1000,
        epochs: int = 10,
        learning_rate: float = 0.0002,
        weight_decay: float = 0.00001,
        layers: list[int] | None = None,
        dropout: float = 0.001,
        metric_interval: int = 1000,
        feature_transform: str = FeatureTransform.NONE,
        *,
        experimental_hyperparameter_tuning: bool = False,
        random_state: int | None = None,
        **kwargs,  # TODO: needed?
    ):
        """Binary Classifier using a feed forward neural network.

        Parameters
        ----------
        input_dim : int, default=10
            Number of input features.

        test_size : float, default=0.2
            Fraction of the data to be used for testing.

        batch_size : int, default=1000
            Batch size for training.

        epochs : int, default=10
            Number of epochs for training.

        learning_rate : float, default=0.0002
            Learning rate for training.

        weight_decay : float, default=0.00001
            Weight decay for training.

        layers : typing.List[int], default=[128, 64, 32]
            typing.List of hidden layer sizes.

        dropout : float, default=0.001
            Dropout probability for training.

        metric_interval : int, default=1000
            Interval for logging metrics during training.

        feature_transform : str, default="none"
            Transform applied to the features before they enter the network,
            either "none" or "quantile". See `_transform_features`.

        experimental_hyperparameter_tuning: bool, default=False
            Whether to use experimental hyperparameter tuning.

        random_state : int, optional
            Random seed for reproducibility of torch, numpy, and train-test-split.

        **kwargs : dict
            Keyword arguments. Will raise a warning if used.

        """
        if layers is None:
            # no narrow bottleneck: when all units of a 5-unit last layer are zero for the
            # target-like PSMs, they all get the output bias, i.e. one tied probability
            layers = [128, 64, 32]
        if feature_transform not in FeatureTransform.get_values():
            raise ValueError(
                f"Unknown feature transform: {feature_transform}. "
                f"Valid options are {FeatureTransform.get_values()}"
            )
        self.test_size = test_size
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.layers = layers
        self.dropout = dropout
        self.input_dim = input_dim
        self.metric_interval = metric_interval
        self.feature_transform = feature_transform
        self.experimental_hyperparameter_tuning = experimental_hyperparameter_tuning

        self.network = None
        self.optimizer = None
        self._fitted = False
        self._quantile_transformer: QuantileTransformer | None = None
        # (transform,) once `use_feature_transform` was called: the next fit takes it instead of fitting its own
        self._given_feature_transform: tuple | None = None

        self.metrics = {
            "epoch": [],
            "batch_count": [],
            "train_loss": [],
            "train_accuracy": [],
            "test_loss": [],
            "test_accuracy": [],
        }

        self._np_rng = np.random.default_rng(seed=random_state)
        if random_state is not None:
            random_state_torch = self._np_rng.integers(0, 1_000_000)
            torch.manual_seed(random_state_torch)
            logger.info(
                f"Classifier: using random state {random_state} for numpy, {random_state_torch} for pytorch"
            )

        if kwargs:
            warnings.warn(f"Unknown arguments: {kwargs}")

    @property
    def fitted(self) -> bool:
        """Return whether the classifier has been fitted."""
        return self._fitted

    def to_state_dict(self) -> dict:
        """Save the state of the classifier as a dictionary.

        Returns
        -------
        dict : dict
            Dictionary containing the state of the classifier.

        """
        state_dict = {
            "_fitted": self._fitted,
            "input_dim": self.input_dim,
            "test_size": self.test_size,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "layers": self.layers,
            "dropout": self.dropout,
            "metric_interval": self.metric_interval,
            "metrics": self.metrics,
            "feature_transform": self.feature_transform,
            "_quantile_transformer": self._quantile_transformer,
        }

        if self._fitted:
            state_dict["network_state_dict"] = self.network.state_dict()

        return state_dict

    def from_state_dict(
        self, state_dict: dict, *, load_hyperparameters: bool = False
    ) -> None:
        """Load the state of the classifier from a dictionary.

        Parameters
        ----------
        state_dict : dict
            Dictionary containing the state of the classifier.

        load_hyperparameters : bool, default=False
            Whether to load hyperparameters from the state dict.

        """
        _state_dict = deepcopy(state_dict)

        self._quantile_transformer = _state_dict.pop("_quantile_transformer")

        if "network_state_dict" in _state_dict:
            self.network = FeedForwardNN(
                input_dim=_state_dict.pop("input_dim"),
                layers=_state_dict.pop("layers"),
                dropout=_state_dict.pop("dropout"),
            )
            self.network.load_state_dict(state_dict.pop("network_state_dict"))
            self._fitted = True

        if load_hyperparameters:
            self.__dict__.update(_state_dict)

    def reset(self) -> None:
        """Set the classifier back to an unfitted state.

        The next fit starts from new random weights, not from the first ones. A retry after
        a collapsed fit needs different start weights.
        """
        self.network = None
        self.optimizer = None
        self._fitted = False
        for values in self.metrics.values():
            values.clear()

    def fit_feature_transform(self, x: np.ndarray) -> QuantileTransformer | None:
        """Return the quantile transform fitted on `x`, None if the raw features are used."""
        return self._fit_feature_transform(x)

    def use_feature_transform(self, transform: QuantileTransformer | None) -> None:
        """Let the next fit take `transform` instead of fitting its own on the training rows."""
        self._given_feature_transform = (transform,)

    def reseed(self, seed: int) -> None:
        """Start the random numbers of the next fit (weights, validation split, batch order, dropout) from `seed`."""
        self._np_rng = np.random.default_rng(seed=seed)
        torch.manual_seed(int(self._np_rng.integers(0, 1_000_000)))

    def _fit_feature_transform(self, x: np.ndarray) -> QuantileTransformer | None:
        """Fit the configured feature transform on the training data.

        Parameters
        ----------
        x : np.ndarray, dtype=float
            Training data of shape (n_samples, n_features).

        Returns
        -------
        QuantileTransformer | None
            The fitted transformer, or None if the raw features are used.

        """
        if self.feature_transform == FeatureTransform.NONE:
            return None

        if len(x) < _MIN_ROWS_FOR_QUANTILE_TRANSFORM:
            logger.warning(
                f"Only {len(x):,} rows available for the quantile feature transform "
                f"(minimum {_MIN_ROWS_FOR_QUANTILE_TRANSFORM:,}), using the raw features instead."
            )
            return None

        return _fit_quantile_transformer(x)

    def _transform_features(self, x: np.ndarray) -> np.ndarray:
        """Map every feature to a standard normal score through its empirical CDF.

        Extreme candidates would otherwise lie outside the training range, where the
        network extrapolates arbitrarily.

        Parameters
        ----------
        x : np.ndarray, dtype=float
            Data of shape (n_samples, n_features).

        Returns
        -------
        x_transformed : np.ndarray, dtype=float
            Transformed data of shape (n_samples, n_features), or the input if no
            transform was fitted.

        """
        if self._quantile_transformer is None:
            return x

        return _quantile_transform(self._quantile_transformer, x)

    @manage_torch_threads(max_threads=2)
    def fit(self, x: np.ndarray, y: np.ndarray) -> None:  # noqa: PLR0915 # Too many statements
        """Fit the classifier to the data.

        Parameters
        ----------
        x : np.ndarray, dtype=float
            Training data of shape (n_samples, n_features).

        y : np.ndarray, dtype=int
            Target values of shape (n_samples,) or (n_samples, n_classes).

        """
        if self._given_feature_transform is not None:
            (self._quantile_transformer,) = self._given_feature_transform
            self._given_feature_transform = None
        else:
            self._quantile_transformer = self._fit_feature_transform(x)
        x = self._transform_features(x)

        if self.experimental_hyperparameter_tuning:
            self.batch_size, self.learning_rate = _get_scaled_training_params(x)
            logger.info(
                f"Estimating optimal hyperparameters - "
                f"samples: {len(x):,}, "
                f"batch_size: {self.batch_size:,}, "
                f"learning_rate: {self.learning_rate:.2e}"
            )

        force_reinit = False

        if self.input_dim != x.shape[1] and self.network is not None:
            warnings.warn(
                "Input dimension of network has changed. Network has been reinitialized."
            )
            force_reinit = True

        # check if network has to be initialized
        if self.network is None or force_reinit:
            self.input_dim = x.shape[1]
            self.network = FeedForwardNN(
                input_dim=self.input_dim,
                layers=self.layers,
                dropout=self.dropout,
            )

        if y.ndim == 2:  # noqa: PLR2004
            y = y[:, 1]

        random_state = self._np_rng.integers(0, 1_000_000)
        logger.info(f"Using random state {random_state} for train-test-split")
        indices_train, indices_test = train_test_split_indices(
            len(x), test_size=self.test_size, random_state=random_state
        )
        x_test = torch.as_tensor(x[indices_test], dtype=torch.float32)
        y_test = torch.Tensor(y[indices_test])

        optimizer = optim.Adam(
            self.network.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        # BCE on the logit: BCELoss on a softmax output loses the gradient wherever the float32
        # probability rounds to 0 or 1.
        loss = nn.BCEWithLogitsLoss()

        # Set model to training mode for BatchNorm
        self.network.train()

        x_train = torch.as_tensor(x[indices_train], dtype=torch.float32)
        y_train = torch.Tensor(y[indices_train])
        del x

        num_batches = (x_train.shape[0] // self.batch_size) - 1
        batch_start_list = np.arange(num_batches) * self.batch_size
        batch_stop_list = np.arange(num_batches) * self.batch_size + self.batch_size

        batch_count = 0

        for epoch in tqdm(range(self.epochs)):
            # shuffle batches
            order = self._np_rng.permutation(num_batches)
            batch_start_list = batch_start_list[order]
            batch_stop_list = batch_stop_list[order]

            for batch_start, batch_stop in zip(
                batch_start_list, batch_stop_list, strict=True
            ):
                x_train_batch = x_train[batch_start:batch_stop]
                y_train_batch = y_train[batch_start:batch_stop]
                y_pred = self.network(x_train_batch)
                loss_value = loss(y_pred, y_train_batch)

                self.network.zero_grad()
                loss_value.backward()
                optimizer.step()

                if batch_count % self.metric_interval == 0:
                    self.network.eval()
                    with torch.no_grad():
                        self.metrics["epoch"].append(epoch)
                        self.metrics["batch_count"].append(batch_count)
                        self.metrics["train_loss"].append(loss_value.item())

                        y_pred_test = self.network(x_test)
                        loss_value = loss(y_pred_test, y_test)
                        self.metrics["test_loss"].append(loss_value.item())

                        y_pred_train = self.network(x_train_batch).detach().numpy()
                        y_pred_test = self.network(x_test).detach().numpy()

                        self.metrics["train_accuracy"].append(
                            np.mean(
                                y_train_batch.detach().numpy() == (y_pred_train > 0)
                            )
                        )

                        self.metrics["test_accuracy"].append(
                            np.mean(y_test.detach().numpy() == (y_pred_test > 0))
                        )
                    self.network.train()

                batch_count += 1

        self._fitted = True

    @manage_torch_threads(max_threads=2)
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
        if not self.fitted:
            raise ValueError("Classifier has not been fitted yet.")

        assert (
            x.ndim == 2  # noqa: PLR2004
        ), "Input data must have batch and feature dimension. (n_samples, n_features)"
        assert (
            x.shape[1] == self.input_dim
        ), "Input data must have the same number of features as the fitted classifier."

        assert self.network is not None, "Network must be initialized after fitting"
        return (self._predict_logit(x) > 0).astype(int)

    @manage_torch_threads(max_threads=2)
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
        if not self.fitted:
            raise ValueError("Classifier has not been fitted yet.")

        assert (
            x.ndim == 2  # noqa: PLR2004
        ), "Input data must have batch and feature dimension. (n_samples, n_features)"
        assert (
            x.shape[1] == self.input_dim
        ), "Input data must have the same number of features as the fitted classifier."

        assert self.network is not None, "Network must be initialized after fitting"
        logit = self._predict_logit(x).astype(np.float64)
        # in float64 the sigmoid keeps the ranking of logits far beyond where float32 rounds to 1
        proba = 1 / (1 + np.exp(-logit))
        return np.stack([1 - proba, proba], axis=1)

    def _predict_logit(self, x: np.ndarray) -> np.ndarray:
        """Return the network's logit for every row, transforming and predicting in chunks."""
        self.network.eval()
        output = np.empty(len(x), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(x), _PREDICT_ROWS_CHUNK_SIZE):
                stop = start + _PREDICT_ROWS_CHUNK_SIZE
                x_chunk = torch.as_tensor(
                    self._transform_features(x[start:stop]), dtype=torch.float32
                )
                output[start:stop] = self.network(x_chunk).numpy()
        return output


class FeedForwardNN(nn.Module):
    """A simple feed forward neural network for FDR estimation."""

    def __init__(
        self,
        input_dim: int,
        layers: list[int] | None = None,
        dropout: float = 0.5,
    ):
        """Built a simple feed forward network for FDR estimation that outputs one logit."""
        if layers is None:
            layers = [20, 10, 5]
        super().__init__()
        self.input_dim = input_dim  # type: ignore[assignment]

        self.layers = [input_dim, *layers]  # type: ignore[assignment]
        self.dropout = dropout  # type: ignore[assignment]

        self._build_model()

    def _build_model(self) -> None:
        """Build the feed forward network model."""
        layers = []
        # add batch norm layer
        layers.append(nn.BatchNorm1d(self.input_dim))
        for i in range(len(self.layers) - 1):
            layers.append(nn.Linear(self.layers[i], self.layers[i + 1]))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(self.dropout))

        layers.append(nn.Linear(self.layers[-1], 1))
        self.fc_layers = nn.Sequential(*layers)

    def forward(self, x: Any) -> Any:  # noqa: ANN401
        """Forward pass through the network, returning the logit of each sample."""
        return self.fc_layers(x).squeeze(1)
