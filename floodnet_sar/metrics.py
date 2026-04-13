"""Evaluation metrics for binary flood segmentation masks."""

from __future__ import annotations

import torch


def _threshold_predictions(logits: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    return (torch.sigmoid(logits) > threshold).float()


def dice_score(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-7) -> float:
    preds = _threshold_predictions(logits)
    preds = preds.reshape(preds.size(0), -1)
    targets = targets.reshape(targets.size(0), -1)
    intersection = (preds * targets).sum(dim=1)
    denom = preds.sum(dim=1) + targets.sum(dim=1)
    return float(((2 * intersection + eps) / (denom + eps)).mean().item())


def iou_score(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-7) -> float:
    preds = _threshold_predictions(logits)
    preds = preds.reshape(preds.size(0), -1)
    targets = targets.reshape(targets.size(0), -1)
    intersection = (preds * targets).sum(dim=1)
    union = preds.sum(dim=1) + targets.sum(dim=1) - intersection
    return float(((intersection + eps) / (union + eps)).mean().item())
