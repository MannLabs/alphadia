"""FDR classifier that corrects the score of an earlier classifier."""

import itertools
import math

import numpy as np
import torch
from torch import nn

from alphadia.fdr.rust_classifier import RustMLPClassifier
from alphadia.fdr.utils import manage_torch_threads

_HIDDEN_LAYERS = (32, 16)
_EPOCHS = 10
# The network is so small that the overhead of a step takes most of the time, so few large steps are fast. A high start
# rate that decays makes up for their number: batches of 512 at a constant rate of 0.001 take about five times longer and
# give the same identifications.
_BATCH_SIZE = 4096
_START_LEARNING_RATE = 0.02

# Beyond this decoy logit a PSM is certain. The bound keeps the loss finite.
_MAX_ABS_LOGIT = 30.0


class ScoreCorrectionClassifier:
    """Cross-fitted network whose output is added to the decoy logit of an earlier classifier.

    The output is 0 before training, so the fit starts from the ranking of the earlier classifier and only leaves it
    where the features give a reason to. A network that gets the earlier logit only as a feature has to learn that
    ranking again. With the ~10,000 PSMs of a plasma run it does not, and it ranks worse than the earlier classifier.

    It has the interface of `RustMLPClassifier`.
    """

    def __init__(self, logit_column: int, random_state: int | None = None):
        """Initialize the classifier.

        Parameters
        ----------
        logit_column : int
            The column of `x` with the decoy logit of the earlier classifier. It is a feature too.

        random_state : int, optional
            Seed for the weight initialisation and the row order.

        """
        self._logit_column = logit_column
        self._np_rng = np.random.default_rng(seed=random_state)

    @manage_torch_threads(max_threads=2)
    def cross_fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        folds: np.ndarray,
        n_folds: int,
        fit_mask: np.ndarray,
    ) -> np.ndarray:
        """Fit one network per fold on the rows of the other folds, and return the decoy probability of every row.

        See `RustMLPClassifier.cross_fit`. Every call starts from new networks.
        """
        seed = int(self._np_rng.integers(0, 2**31))
        generator = torch.Generator().manual_seed(seed)
        x = np.ascontiguousarray(x, dtype=np.float32)
        earlier_logit = torch.from_numpy(
            x[:, self._logit_column].clip(-_MAX_ABS_LOGIT, _MAX_ABS_LOGIT)
        )
        features = torch.from_numpy(
            RustMLPClassifier.transform_features(x, fit_mask, seed)
        )
        labels = torch.from_numpy(np.asarray(y, dtype=np.float32))

        logit = np.empty(len(y), dtype=np.float64)
        for fold in range(n_folds):
            is_scored = np.ones(len(y), dtype=bool) if n_folds == 1 else folds == fold
            is_fit = fit_mask if n_folds == 1 else fit_mask & ~is_scored
            network = self._fit(
                features[is_fit], earlier_logit[is_fit], labels[is_fit], generator
            )
            with torch.no_grad():
                correction = network(features[is_scored])[:, 0]
            logit[is_scored] = earlier_logit[is_scored] + correction
        return 1 / (1 + np.exp(-logit))

    def reset(self) -> None:
        """Do nothing, because every fit starts from new networks."""

    @staticmethod
    def _fit(
        features: torch.Tensor,
        earlier_logit: torch.Tensor,
        labels: torch.Tensor,
        generator: torch.Generator,
    ) -> nn.Sequential:
        """Return a network fit to correct `earlier_logit`."""
        network = _new_network(features.shape[1], generator)
        optimizer = torch.optim.Adam(network.parameters(), lr=_START_LEARNING_RATE)
        n_steps = _EPOCHS * math.ceil(len(labels) / _BATCH_SIZE)
        decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_steps)
        loss_of = nn.BCEWithLogitsLoss()
        for _ in range(_EPOCHS):
            order = torch.randperm(len(labels), generator=generator)
            for rows in order.split(_BATCH_SIZE):
                optimizer.zero_grad()
                logit = earlier_logit[rows] + network(features[rows])[:, 0]
                loss_of(logit, labels[rows]).backward()
                optimizer.step()
                decay.step()
        return network


def _new_network(n_features: int, generator: torch.Generator) -> nn.Sequential:
    """A fully connected ReLU network with one output, which is 0 for every input."""
    sizes = [n_features, *_HIDDEN_LAYERS]
    modules = []
    for n_in, n_out in itertools.pairwise(sizes):
        layer = nn.Linear(n_in, n_out)
        # the start weights of torch, from the generator of this fit instead of the global one
        bound = 1 / n_in**0.5
        with torch.no_grad():
            layer.weight.uniform_(-bound, bound, generator=generator)
            layer.bias.uniform_(-bound, bound, generator=generator)
        modules += [layer, nn.ReLU()]
    output = nn.Linear(sizes[-1], 1)
    nn.init.zeros_(output.weight)
    nn.init.zeros_(output.bias)
    return nn.Sequential(*modules, output)
