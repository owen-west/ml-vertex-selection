"""Classify the best vertex in each grid cell."""

import torch
from torch import nn
from torch.nn import functional as F

from src.ml.features import NUM_FEATURES


class CandidateMLP(nn.Module):
    """Score every candidate independently with a shared MLP."""

    def __init__(self, num_features=NUM_FEATURES):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(num_features, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, features, valid_mask=None):
        """Map (batch, candidates, features) to (batch, candidates)."""
        if valid_mask is not None:
            if valid_mask.dtype != torch.bool or valid_mask.shape != features.shape[:-1]:
                raise ValueError("valid_mask must be boolean and match the candidate dimensions")
            # Discard padding before the MLP so even nonfinite placeholders cannot affect gradients.
            features = features.masked_fill(~valid_mask.unsqueeze(-1), 0)
        return self.scorer(features).squeeze(-1)

    @staticmethod
    def _validate_mask(scores, valid_mask):
        if scores.ndim != 2 or valid_mask.shape != scores.shape or valid_mask.dtype != torch.bool:
            raise ValueError("scores and boolean valid_mask must have shape (batch, candidates)")
        if not scores.shape[0] or not valid_mask.any(dim=1).all():
            raise ValueError("A batch must contain cells with at least one valid candidate each")

    def loss(self, scores, valid_mask, oracle_index, *, reduction="mean"):
        """Compute masked cross-entropy against the oracle candidate row."""
        self._validate_mask(scores, valid_mask)
        if oracle_index.shape != scores.shape[:1] or oracle_index.dtype != torch.long:
            raise ValueError("oracle_index must be a long tensor with one index per cell")
        if (torch.any((oracle_index < 0) | (oracle_index >= scores.shape[1]))
                or not valid_mask.gather(1, oracle_index[:, None]).all()):
            raise ValueError("Every oracle index must refer to a valid candidate")
        return F.cross_entropy(scores.masked_fill(~valid_mask, -torch.inf), oracle_index, reduction=reduction)

    def select(self, scores, valid_mask):
        """Return one valid candidate-row index per cell from precomputed scores."""
        self._validate_mask(scores, valid_mask)
        choices = scores.masked_fill(~valid_mask, -torch.inf).argmax(dim=1)
        first_valid = valid_mask.to(torch.int64).argmax(dim=1)
        return torch.where(valid_mask.gather(1, choices[:, None]).squeeze(1), choices, first_valid)

    @torch.no_grad()
    def predict(self, features, valid_mask):
        """Score features and return one valid candidate-row index per cell."""
        return self.select(self(features, valid_mask), valid_mask)
