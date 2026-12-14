# Copyright (c) 2024-2026, Taha Majlesi
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/tahamajs/NeuralOps/graphs/contributors
"""Lightweight CPU forward-pass smoke tests for flagship ATTENTION_REGISTRY mechanisms."""

import pytest
import torch

from neuralops.core.registry import ATTENTION_REGISTRY, create_attention

CORE_CPU_MECHANISMS = [
    "full_attention",
    "padre_attention",
    "cosformer",
    "svd_attention",
    "eat",
    "primal_attention",
    "decay_linear_attention",
]


@pytest.mark.parametrize("name", CORE_CPU_MECHANISMS)
def test_flagship_attention_cpu_forward_smoke(name: str) -> None:
    """Verify flagship registered attention modules instantiate and preserve (B, L, D) shape on CPU."""
    assert ATTENTION_REGISTRY.get(name) is not None, f"Expected registered attention '{name}'"
    module = create_attention(name, dim=64, num_heads=4)
    module.eval()

    x = torch.randn(2, 16, 64)
    with torch.no_grad():
        out = module(x)

    y = out[0] if isinstance(out, tuple) else out
    assert isinstance(y, torch.Tensor)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
