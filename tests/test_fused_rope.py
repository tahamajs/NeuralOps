#!/usr/bin/env python3
# Copyright (c) 2024-2026, Taha Majlesi
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/tahamajs/NeuralOps/graphs/contributors
"""Tests for fused RoPE embedding."""

import torch
from neuralops.core.utils.rope import fused_rope_embedding, apply_rotary_pos_emb


def test_fused_rope_embedding():
    torch.manual_seed(42)
    B, H, N, D = 2, 4, 16, 64
    q = torch.randn(B, H, N, D)
    k = torch.randn(B, H, N, D)
    cos = torch.randn(1, 1, N, D)
    sin = torch.randn(1, 1, N, D)

    q_ref, k_ref = apply_rotary_pos_emb(q, k, cos, sin)
    q_fused, k_fused = fused_rope_embedding(q, k, cos, sin)

    assert torch.allclose(q_ref, q_fused, atol=1e-5)
    assert torch.allclose(k_ref, k_fused, atol=1e-5)
