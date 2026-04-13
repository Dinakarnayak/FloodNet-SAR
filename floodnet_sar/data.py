"""Synthetic SAR-like dataset utilities for flood segmentation experiments."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import Dataset


@dataclass
class SyntheticSARConfig:
    image_size: int = 128
    length: int = 300
    seed: int = 42


class SyntheticSARDataset(Dataset):
    """
    Creates synthetic SAR backscatter images and flood masks.

    The generator combines smooth terrain-like texture, speckle noise, and random
    elliptical flooded regions to create a lightweight benchmark.
    """

    def __init__(self, config: SyntheticSARConfig) -> None:
        self.config = config
        self.generator = torch.Generator().manual_seed(config.seed)

    def __len__(self) -> int:
        return self.config.length

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        del idx
        n = self.config.image_size

        # SAR-like background (textured terrain + multiplicative speckle noise).
        base = torch.rand((1, n, n), generator=self.generator)
        smooth = torch.nn.functional.avg_pool2d(base, kernel_size=7, stride=1, padding=3)
        speckle = torch.randn((1, n, n), generator=self.generator) * 0.15

        # Flood mask as sum of random soft ellipses thresholded to binary.
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, n), torch.linspace(-1, 1, n), indexing="ij")
        mask = torch.zeros((n, n), dtype=torch.float32)
        num_blobs = int(torch.randint(1, 4, (1,), generator=self.generator).item())
        for _ in range(num_blobs):
            cx = torch.empty(1).uniform_(-0.5, 0.5, generator=self.generator).item()
            cy = torch.empty(1).uniform_(-0.5, 0.5, generator=self.generator).item()
            rx = torch.empty(1).uniform_(0.12, 0.35, generator=self.generator).item()
            ry = torch.empty(1).uniform_(0.08, 0.30, generator=self.generator).item()
            blob = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
            mask = torch.maximum(mask, blob.float())

        # Flooded regions are typically lower backscatter in calm open-water SAR.
        image = smooth + speckle
        image = image - 0.35 * mask.unsqueeze(0)
        image = (image - image.min()) / (image.max() - image.min() + 1e-6)

        return image.float(), mask.unsqueeze(0).float()
