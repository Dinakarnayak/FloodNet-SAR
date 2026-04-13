"""Training and evaluation helpers shared by segmentation experiments."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader

from floodnet_sar.metrics import dice_score, iou_score


@dataclass
class EpochStats:
    loss: float
    dice: float
    iou: float


def run_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, optimizer: torch.optim.Optimizer | None = None) -> EpochStats:
    """Run one epoch in train mode when optimizer is provided, otherwise eval mode."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = criterion(logits, masks)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_dice += dice_score(logits.detach(), masks) * batch_size
        total_iou += iou_score(logits.detach(), masks) * batch_size

    n = len(loader.dataset)
    return EpochStats(loss=total_loss / n, dice=total_dice / n, iou=total_iou / n)
