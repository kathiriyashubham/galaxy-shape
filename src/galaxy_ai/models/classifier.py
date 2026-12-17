"""EfficientNet classifier built with timm, plus staged (un)freezing helpers."""

from __future__ import annotations

from typing import Any

import timm
from torch import nn

UNFREEZE_MODES = ("head", "last_blocks", "all")


def build_classifier(cfg: dict[str, Any], pretrained: bool | None = None) -> nn.Module:
    """Create the timm model with a new head (``pretrained`` overrides the config)."""
    model_cfg = cfg["model"]
    use_pretrained = model_cfg["pretrained"] if pretrained is None else pretrained
    return timm.create_model(
        model_cfg["name"],
        pretrained=use_pretrained,
        num_classes=len(cfg["dataset"]["class_names"]),
        drop_rate=model_cfg["drop_rate"],
    )


def set_trainable(model: nn.Module, mode: str, last_blocks: int = 0) -> int:
    """Unfreeze the head, the last blocks or everything; return the trainable param count."""
    if mode not in UNFREEZE_MODES:
        raise ValueError(f"Unknown unfreeze mode '{mode}'; expected one of {UNFREEZE_MODES}")
    for p in model.parameters():
        p.requires_grad = mode == "all"
    if mode != "all":
        modules: list[nn.Module] = [model.get_classifier()]
        if mode == "last_blocks":
            if not hasattr(model, "blocks") or last_blocks < 1:
                raise ValueError("'last_blocks' needs a model with .blocks and last_blocks >= 1")
            if last_blocks > len(model.blocks):
                raise ValueError(f"last_blocks={last_blocks} > {len(model.blocks)} stages")
            modules += [model.conv_head, model.bn2, *model.blocks[-last_blocks:]]
        for module in modules:
            for p in module.parameters():
                p.requires_grad = True
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
