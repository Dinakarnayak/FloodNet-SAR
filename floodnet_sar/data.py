"""Dataset utilities for SAR flood-segmentation experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


@dataclass
class SyntheticSARConfig:
    """Configuration for the synthetic fallback dataset."""

    image_size: int = 128
    length: int = 300
    seed: int = 42


class SyntheticSARDataset(Dataset):
    """
    Creates synthetic SAR backscatter images and flood masks.

    This is a lightweight fallback dataset used when the real Sen1Floods11
    files are not available locally.
    """

    def __init__(self, config: SyntheticSARConfig) -> None:
        self.config = config
        self.generator = torch.Generator().manual_seed(config.seed)

    def __len__(self) -> int:
        return self.config.length

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        del idx
        n = self.config.image_size

        # Background: smooth terrain-like SAR texture with additive speckle.
        base = torch.rand((1, n, n), generator=self.generator)
        smooth = torch.nn.functional.avg_pool2d(base, kernel_size=7, stride=1, padding=3)
        speckle = torch.randn((1, n, n), generator=self.generator) * 0.15

        # Flood mask: random ellipses to mimic flood extents.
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

        image = smooth + speckle
        image = image - 0.35 * mask.unsqueeze(0)
        image = (image - image.min()) / (image.max() - image.min() + 1e-6)

        return image.float(), mask.unsqueeze(0).float()


@dataclass
class Sen1Floods11Config:
    """Configuration for loading Sen1Floods11 Essentials-style data."""

    root: Path
    split: str = "train"
    image_subdir: str = "S1"
    mask_subdir: str = "Labels"
    image_suffixes: tuple[str, ...] = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".npy")
    mask_suffixes: tuple[str, ...] = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".npy")


class Sen1Floods11Dataset(Dataset):
    """
    Dataset for the Kaggle Sen1Floods11 Essentials package.

    Expected layout (flexible to common variants):
      <root>/<split>/<image_subdir>/*
      <root>/<split>/<mask_subdir>/*

    Matching is done by filename stem so `tile_001.tif` pairs with
    `tile_001.tif` (or `tile_001.npy`, etc.) in the mask directory.
    """

    def __init__(self, config: Sen1Floods11Config) -> None:
        self.config = config
        self.image_dir = config.root / config.split / config.image_subdir
        self.mask_dir = config.root / config.split / config.mask_subdir

        if not self.image_dir.exists() or not self.mask_dir.exists():
            raise FileNotFoundError(
                "Could not find Sen1Floods11 folders. "
                f"Expected: {self.image_dir} and {self.mask_dir}"
            )

        image_files = sorted(self._collect_files(self.image_dir, config.image_suffixes))
        mask_map = {p.stem: p for p in self._collect_files(self.mask_dir, config.mask_suffixes)}

        self.pairs: list[tuple[Path, Path]] = []
        for image_path in image_files:
            mask_path = mask_map.get(image_path.stem)
            if mask_path is not None:
                self.pairs.append((image_path, mask_path))

        if not self.pairs:
            raise RuntimeError(
                "No aligned image/mask pairs found in Sen1Floods11 directories. "
                "Check folder names or suffix filters."
            )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, mask_path = self.pairs[idx]
        image = self._load_array(image_path)
        mask = self._load_array(mask_path)

        # Ensure channel-first tensors with a single SAR channel.
        if image.ndim == 2:
            image = image[None, ...]
        elif image.ndim == 3:
            image = image[:1, ...]

        if mask.ndim == 3:
            mask = mask[0, ...]

        image = self._minmax_normalize(image.astype(np.float32))
        mask = (mask > 0).astype(np.float32)[None, ...]

        return torch.from_numpy(image), torch.from_numpy(mask)

    @staticmethod
    def _collect_files(folder: Path, suffixes: Iterable[str]) -> list[Path]:
        suffix_set = {s.lower() for s in suffixes}
        return [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in suffix_set]

    @staticmethod
    def _load_array(path: Path) -> np.ndarray:
        if path.suffix.lower() == ".npy":
            arr = np.load(path)
        else:
            arr = np.array(Image.open(path))

        if arr.ndim == 3:
            # PIL images are HxWxC; convert to CxHxW.
            arr = np.moveaxis(arr, -1, 0)
        return arr

    @staticmethod
    def _minmax_normalize(image: np.ndarray) -> np.ndarray:
        low = float(image.min())
        high = float(image.max())
        return (image - low) / (high - low + 1e-6)
