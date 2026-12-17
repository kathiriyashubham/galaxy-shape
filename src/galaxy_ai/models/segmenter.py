"""U-Net with a timm EfficientNet encoder; outputs one logit map per task (spiral, bar)."""

from __future__ import annotations

from typing import Any

import timm
import torch
from torch import nn
from torch.nn import functional as nnf


class DecoderBlock(nn.Module):
    """Upsample ×2, join the encoder skip, then two 3×3 conv-BN-ReLU layers."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None) -> torch.Tensor:
        x = nnf.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.convs(x)


class GalaxyUNet(nn.Module):
    """Encoder features at strides 2–32 feed a 5-block decoder back to full resolution."""

    def __init__(
        self, encoder_name: str, pretrained: bool, decoder_channels: list[int], num_tasks: int
    ) -> None:
        super().__init__()
        self.encoder = timm.create_model(encoder_name, pretrained=pretrained, features_only=True)
        enc_channels = self.encoder.feature_info.channels()  # strides 2, 4, 8, 16, 32
        if len(enc_channels) != len(decoder_channels):
            raise ValueError(
                f"{len(decoder_channels)} decoder stages for {len(enc_channels)} encoder stages"
            )
        skips = [*enc_channels[-2::-1], 0]  # deepest skip first; the last block has none
        ins = [enc_channels[-1], *decoder_channels[:-1]]
        self.blocks = nn.ModuleList(
            DecoderBlock(i, s, o) for i, s, o in zip(ins, skips, decoder_channels, strict=True)
        )
        self.head = nn.Conv2d(decoder_channels[-1], num_tasks, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        y = features[-1]
        skips = [*features[-2::-1], None]
        for block, skip in zip(self.blocks, skips, strict=True):
            y = block(y, skip)
        return self.head(y)


def build_segmenter(cfg: dict[str, Any], pretrained: bool | None = None) -> GalaxyUNet:
    """Create the U-Net from the config (``pretrained`` overrides the config)."""
    model_cfg = cfg["model"]
    return GalaxyUNet(
        model_cfg["encoder"],
        model_cfg["pretrained"] if pretrained is None else pretrained,
        list(model_cfg["decoder_channels"]),
        num_tasks=2,
    )
