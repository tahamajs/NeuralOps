#!/usr/bin/env python3
# Copyright (c) 2024-2026, Taha Majlesi
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/tahamajs/NeuralOps/graphs/contributors

from .testing_utils import MockConfig, DummyDistilBertAttention
import pytest

import os
import sys
import traceback

import torch


from neuralops.attentions.adasplash_attention import AdaSplashAttention
from neuralops.attentions.cluster_attention import ClusterAttention
from neuralops.attentions.galerkin_attention import GalerkinAttention
from neuralops.attentions.hamming_attention import HammingAttention
from neuralops.attentions.performer_attention import PerformerAttention


def _run_attention_test(module, name):
    print(f"Testing {name}...")
    x = torch.randn(2, 128, 768, requires_grad=True)
    out = module(x)
    if isinstance(out, tuple):
        out = out[0]
    loss = out.sum()
    loss.backward()
    assert x.grad is not None and not torch.isnan(x.grad).any(), "Gradient is NaN or None"
    print(f"{name} passed.")


@pytest.mark.parametrize(
    "attn_cls,name",
    [
        (ClusterAttention, "ClusterAttention"),
        (AdaSplashAttention, "AdaSplashAttention"),
        (HammingAttention, "HammingAttention"),
        (GalerkinAttention, "GalerkinAttention"),
        (PerformerAttention, "PerformerAttention"),
    ],
)
def test_all_attentions(attn_cls, name):
    config = MockConfig(hidden_size=768)
    module = attn_cls(config)
    _run_attention_test(module, name)


def main():
    print("Testing Attentions...")
    config = MockConfig()
    for attn_cls, name in [
        (ClusterAttention, "ClusterAttention"),
        (AdaSplashAttention, "AdaSplashAttention"),
        (HammingAttention, "HammingAttention"),
        (GalerkinAttention, "GalerkinAttention"),
        (PerformerAttention, "PerformerAttention"),
    ]:
        try:
            _run_attention_test(attn_cls(config), name)
        except Exception as e:
            print(f"{name} failed: {e}")
            traceback.print_exc()


if __name__ == "__main__":
    main()
