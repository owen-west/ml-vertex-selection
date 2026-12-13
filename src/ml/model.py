"""Shared candidate scoring and masked cell-level objectives."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from src.ml.features import NUM_FEATURES


class CandidateMLP(nn.Module):
    """Score every candidate independently with a shared MLP."""

    def __init__(self, num_features=NUM_FEATURES, *, objective="classification",
                 regression_loss="mse", huber_delta=1.0):
        super().__init__()
        if objective not in ("classification", "regression", "error_aware"):
            raise ValueError(f"Unknown objective: {objective}")
        if regression_loss not in ("mse", "huber"):
            raise ValueError(f"Unknown regression loss: {regression_loss}")
        if num_features < 1 or not math.isfinite(huber_delta) or huber_delta <= 0:
            raise ValueError("num_features and huber_delta must be positive")
        self.objective = objective
        self.regression_loss = regression_loss
        self.huber_delta = huber_delta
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

    def loss(self, scores, valid_mask, *, oracle_index=None, rmse=None):
        """Compute a scalar objective from candidate scores and labels."""
        totals, weights = self.loss_terms(scores, valid_mask, oracle_index=oracle_index, rmse=rmse)
        return totals.sum() / weights.sum()

    def loss_terms(self, scores, valid_mask, *, oracle_index=None, rmse=None):
        """Return per-cell loss totals and weights for exact aggregation across batches."""
        self._validate_mask(scores, valid_mask)
        if self.objective == "classification":
            if (oracle_index is None or oracle_index.shape != scores.shape[:1]
                    or oracle_index.dtype != torch.long):
                raise ValueError("oracle_index must be a long tensor with one index per cell")
            if (torch.any((oracle_index < 0) | (oracle_index >= scores.shape[1]))
                    or not valid_mask.gather(1, oracle_index[:, None]).all()):
                raise ValueError("Every oracle index must refer to a valid candidate")
            losses = F.cross_entropy(scores.masked_fill(~valid_mask, -torch.inf), oracle_index, reduction="none")
            return losses, torch.ones_like(losses)

        if rmse is None or rmse.shape != scores.shape or not rmse.is_floating_point():
            raise ValueError("rmse must be a floating-point tensor matching scores")
        if self.objective == "error_aware":
            probabilities = scores.masked_fill(~valid_mask, -torch.inf).softmax(dim=1)
            expected_error = (probabilities * rmse.masked_fill(~valid_mask, 0)).sum(dim=1)
            return expected_error, torch.ones_like(expected_error)

        # Reduce over valid candidates only. Match dtypes for the loss and its backward pass.
        dtype = torch.promote_types(scores.dtype, rmse.dtype)
        predictions = scores.masked_fill(~valid_mask, 0).to(dtype)
        targets = rmse.masked_fill(~valid_mask, 0).to(dtype)
        if self.regression_loss == "huber":
            losses = F.huber_loss(predictions, targets, delta=self.huber_delta, reduction="none")
        else:
            losses = F.mse_loss(predictions, targets, reduction="none")
        return losses.sum(dim=1), valid_mask.sum(dim=1)

    def select(self, scores, valid_mask):
        """Return one valid candidate-row index per cell from precomputed scores."""
        self._validate_mask(scores, valid_mask)
        ranking = -scores if self.objective == "regression" else scores
        choices = ranking.masked_fill(~valid_mask, -torch.inf).argmax(dim=1)
        # Handle ties with the masked sentinel, such as all valid regression scores being +inf.
        first_valid = valid_mask.to(torch.int64).argmax(dim=1)
        return torch.where(valid_mask.gather(1, choices[:, None]).squeeze(1), choices, first_valid)

    @torch.no_grad()
    def predict(self, features, valid_mask):
        """Score features and return one valid candidate-row index per cell."""
        return self.select(self(features, valid_mask), valid_mask)
