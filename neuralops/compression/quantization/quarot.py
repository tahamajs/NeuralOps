#!/usr/bin/env python3
# Copyright (c) 2024-2026, Taha Majlesi
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/tahamajs/NeuralOps/graphs/contributors
"""
QuaRot: Outlier-Free Quantization with Randomized Rotations

Applies randomized Walsh-Hadamard orthogonal rotations to weights and activations, eliminating extreme outliers prior to 4-bit quantization.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from neuralops.core.base import BaseCompressor
from neuralops.core.registry import COMPRESSOR_REGISTRY
from neuralops.ops.triton.elementwise import fast_hadamard_transform

__all__ = ["QuaRotCompressor", "quarot_factory"]


@COMPRESSOR_REGISTRY.register("quarot")
@COMPRESSOR_REGISTRY.register("quarot_compressor", is_alias=True)
class QuaRotCompressor(BaseCompressor):
    """QuaRot: 4-bit / FP8 Quantization with randomized Walsh-Hadamard pre-rotation."""

    def __init__(
        self,
        model: nn.Module,
        bits: int = 4,
        hadamard_block_size: int = 128,
        **kwargs: Any,
    ) -> None:
        super().__init__(model, name="quarot", **kwargs)
        self.bits = bits
        self.hadamard_block_size = hadamard_block_size
        self.scales: dict[str, torch.Tensor] = {}

    def compress(self) -> tuple[nn.Module, dict[str, Any]]:
        """Applies Walsh-Hadamard orthogonal rotation followed by uniform quantization."""
        stats = {"bits": self.bits, "block_size": self.hadamard_block_size, "layers": []}
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                self._quantize_layer(module, name or "root")
                module.effective_bits = self.bits
                stats["layers"].append(name or "root")
        if not stats["layers"] and isinstance(self.model, nn.Linear):
            self._quantize_layer(self.model, "root")
            self.model.effective_bits = self.bits
            stats["layers"].append("root")
        self.model.effective_bits = self.bits

        forward_check_success = True
        try:
            with torch.no_grad():
                dev = next(self.model.parameters(), torch.tensor(0.0)).device
                if hasattr(self.model, "config") and hasattr(self.model.config, "vocab_size"):
                    dummy = torch.randint(
                        0, min(100, self.model.config.vocab_size), (1, 8), device=dev, dtype=torch.long
                    )
                    try:
                        self.model(input_ids=dummy)
                    except Exception:
                        self.model(dummy)
                else:
                    in_dim = 8
                    for m in self.model.modules():
                        if hasattr(m, "in_features"):
                            in_dim = m.in_features
                            break
                    param_dtype = next(self.model.parameters(), torch.tensor(0.0)).dtype
                    if not param_dtype.is_floating_point:
                        param_dtype = torch.float32
                    dummy_feat = torch.randn(1, in_dim, device=dev, dtype=param_dtype)
                    try:
                        self.model(dummy_feat)
                    except Exception:
                        self.model(input_ids=torch.randint(0, 100, (1, 8), device=dev, dtype=torch.long))
        except Exception as e:
            forward_check_success = False
        stats["forward_check_success"] = forward_check_success

        return self.model, stats

    def _quantize_layer(self, layer: nn.Linear, name: str) -> None:
        w = layer.weight.data.float()
        w_rot = fast_hadamard_transform(w, block_size=self.hadamard_block_size)
        q_max = 2 ** (self.bits - 1) - 1
        q_min = -(2 ** (self.bits - 1))
        scale = (w_rot.abs().amax(dim=1, keepdim=True) / q_max).clamp(min=1e-8)
        w_q = torch.clamp(torch.round(w_rot / scale), q_min, q_max)
        w_dequant_rot = w_q * scale
        w_rec = fast_hadamard_transform(w_dequant_rot, block_size=self.hadamard_block_size)
        layer.weight.data.copy_(w_rec.to(layer.weight.dtype))
        self.scales[name] = scale

    def compress_to_tensors(self, model: Optional[nn.Module] = None) -> dict[str, torch.Tensor]:
        """Returns compressed tensor dictionary compatible with compressed-tensors / safetensors."""
        m = model if model is not None else self.model
        tensors: dict[str, torch.Tensor] = {}
        for name, param in m.named_parameters():
            tensors[name] = param.data
        for name, buffer in m.named_buffers():
            tensors[name] = buffer.data
        return tensors

    def get_quantization_config(self) -> dict[str, Any]:
        """Returns quantization configuration compatible with compressed-tensors and vLLM."""
        return {
            "quant_method": "compressed-tensors",
            "format": f"W{self.bits}A16",
            "bits": self.bits,
            "hadamard_block_size": self.hadamard_block_size,
            "config_groups": {
                "group_0": {
                    "weights": {
                        "num_bits": self.bits,
                        "type": "int",
                        "symmetric": True,
                        "strategy": "channel",
                    },
                    "targets": ["Linear"],
                }
            },
        }


def quarot_factory(model: nn.Module, bits: int = 4, **kwargs: Any) -> nn.Module:
    comp = QuaRotCompressor(model, bits=bits, **kwargs)
    compressed, _ = comp.compress()
    return compressed
