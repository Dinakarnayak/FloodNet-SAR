"""Baseline U-Net for SAR flood segmentation."""

from __future__ import annotations

import torch
import torch.nn as nn

from floodnet_sar.models.blocks import ConvBlock, UpConv


class UNet(nn.Module):
    """Standard U-Net with symmetric encoder-decoder skip connections."""

    def __init__(self, in_channels: int = 1, out_channels: int = 1, features: tuple[int, ...] = (32, 64, 128, 256)) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc1 = ConvBlock(in_channels, features[0])
        self.enc2 = ConvBlock(features[0], features[1])
        self.enc3 = ConvBlock(features[1], features[2])
        self.enc4 = ConvBlock(features[2], features[3])

        self.bottleneck = ConvBlock(features[3], features[3] * 2)

        self.up4 = UpConv(features[3] * 2, features[3])
        self.dec4 = ConvBlock(features[3] * 2, features[3])
        self.up3 = UpConv(features[3], features[2])
        self.dec3 = ConvBlock(features[2] * 2, features[2])
        self.up2 = UpConv(features[2], features[1])
        self.dec2 = ConvBlock(features[1] * 2, features[1])
        self.up1 = UpConv(features[1], features[0])
        self.dec1 = ConvBlock(features[0] * 2, features[0])

        self.head = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        s4 = self.enc4(self.pool(s3))

        b = self.bottleneck(self.pool(s4))

        d4 = self.up4(b)
        d4 = self.dec4(torch.cat((s4, d4), dim=1))
        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat((s3, d3), dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat((s2, d2), dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat((s1, d1), dim=1))

        return self.head(d1)
