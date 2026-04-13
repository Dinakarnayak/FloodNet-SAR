"""Attention U-Net for SAR flood segmentation."""

from __future__ import annotations

import torch
import torch.nn as nn

from floodnet_sar.models.blocks import AttentionGate, ConvBlock, UpConv


class AttentionUNet(nn.Module):
    """
    U-Net variant where each skip connection is filtered by an attention gate.

    This is useful for SAR imagery where speckle noise and clutter can overwhelm
    raw skip features from shallow layers.
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 1, features: tuple[int, ...] = (32, 64, 128, 256)) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc1 = ConvBlock(in_channels, features[0])
        self.enc2 = ConvBlock(features[0], features[1])
        self.enc3 = ConvBlock(features[1], features[2])
        self.enc4 = ConvBlock(features[2], features[3])

        self.bottleneck = ConvBlock(features[3], features[3] * 2)

        self.up4 = UpConv(features[3] * 2, features[3])
        self.att4 = AttentionGate(features[3], features[3], features[2])
        self.dec4 = ConvBlock(features[3] * 2, features[3])

        self.up3 = UpConv(features[3], features[2])
        self.att3 = AttentionGate(features[2], features[2], features[1])
        self.dec3 = ConvBlock(features[2] * 2, features[2])

        self.up2 = UpConv(features[2], features[1])
        self.att2 = AttentionGate(features[1], features[1], features[0])
        self.dec2 = ConvBlock(features[1] * 2, features[1])

        self.up1 = UpConv(features[1], features[0])
        self.att1 = AttentionGate(features[0], features[0], max(8, features[0] // 2))
        self.dec1 = ConvBlock(features[0] * 2, features[0])

        self.head = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder pathway collects multi-scale context.
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        s4 = self.enc4(self.pool(s3))

        # Bottleneck captures the coarsest semantic representation.
        b = self.bottleneck(self.pool(s4))

        # Decoder pathway applies attention gates before skip fusion.
        d4 = self.up4(b)
        s4_att = self.att4(d4, s4)
        d4 = self.dec4(torch.cat((s4_att, d4), dim=1))

        d3 = self.up3(d4)
        s3_att = self.att3(d3, s3)
        d3 = self.dec3(torch.cat((s3_att, d3), dim=1))

        d2 = self.up2(d3)
        s2_att = self.att2(d2, s2)
        d2 = self.dec2(torch.cat((s2_att, d2), dim=1))

        d1 = self.up1(d2)
        s1_att = self.att1(d1, s1)
        d1 = self.dec1(torch.cat((s1_att, d1), dim=1))

        return self.head(d1)
