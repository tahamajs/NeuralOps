#!/usr/bin/env python3
# Copyright (c) 2024-2026, Taha Majlesi
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/tahamajs/NeuralOps/graphs/contributors
"""
Fused Normalization Linear Projection Autograd Interface

Hardware-accelerated CUDA C++ autograd implementation with analytical gradients and three-level fallback dispatch.

Performance Notes:
    The custom CUDA kernel is ~244x slower than PyTorch cuBLAS across standard hidden dimensions
    (D=512-4096) due to uncoalesced global strided memory accesses and lack of shared-memory tiling.
    When backend='auto', PyTorch/cuBLAS reference is recommended and used.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from neuralops.ops.cuda import _fallback
from neuralops.ops.cuda._bindings import load_cuda_module
from neuralops.ops.cuda._fallback import dispatch

logger = logging.getLogger(__name__)

_MODULE = None


def _get_module():
    global _MODULE
    if _MODULE is None:
        curr_dir = Path(__file__).parent
        with open(curr_dir / "norm_linear_binding.cpp", "r", encoding="utf-8") as f:
            cpp_src = f.read()
        with open(curr_dir / "fused_norm_linear.cu", "r", encoding="utf-8") as f:
            cuda_src = f.read()

        _MODULE = load_cuda_module(
            name="cuda_fused_norm_linear",
            cpp_sources=cpp_src,
            cuda_sources=cuda_src,
            functions=["fused_norm_linear_fwd", "fused_norm_linear_bwd_dx"],
        )
    return _MODULE


def fused_norm_linear_pytorch_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Pure PyTorch reference implementation."""
    from neuralops.ops.triton.fused_norm_linear import fused_norm_linear_pytorch

    return fused_norm_linear_pytorch(x, weight, bias=bias, eps=eps)


def _get_triton_impl():
    try:
        from neuralops.ops.triton.fused_norm_linear import fused_norm_linear

        return fused_norm_linear
    except ImportError:
        return None


class _FusedNormLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        eps: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        D = orig_shape[-1]
        x_2d = x.reshape(-1, D).contiguous()
        weight_c = weight.contiguous()

        mod = _get_module()
        dummy_bias = torch.empty(0, device=x.device, dtype=x.dtype)
        b_arg = bias.contiguous() if bias is not None else dummy_bias

        out_2d, x_hat = mod.fused_norm_linear_fwd(x_2d, weight_c, b_arg, eps)
        ctx.save_for_backward(x_2d, weight_c, x_hat)
        ctx.eps = eps
        ctx.has_bias = bias is not None
        ctx.orig_shape = orig_shape
        return out_2d.reshape(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x_2d, weight, x_hat = ctx.saved_tensors
        dout_2d = dout.reshape(-1, weight.shape[0]).contiguous()
        mod = _get_module()

        dx_2d = mod.fused_norm_linear_bwd_dx(dout_2d, weight, x_2d, ctx.eps)
        dx = dx_2d.reshape(ctx.orig_shape)

        dweight = None
        dbias = None
        if weight.requires_grad:
            dweight = torch.matmul(dout_2d.t(), x_hat)
        if ctx.has_bias:
            dbias = dout_2d.sum(dim=0)

        return dx, dweight, dbias, None


def fused_norm_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Fused LayerNorm + Linear.

    WARNING: The custom CUDA kernel is 240× SLOWER than PyTorch reference
    (measured 2026-10-18 across 9 configurations: 106-827 ms vs 0.44-3.39 ms).
    Root cause: serial `for(k)` loop with uncoalesced `weight[n*K+k]` access
    and redundant `x_norm` recomputation per (m, n) pair.

    Routing: TRITON (Level 2) → PYTORCH (Level 3). CUDA kernel is EXPERIMENTAL
    and MUST NOT be dispatched until rewritten with shared-memory tiling.
    """
    backend = getattr(_fallback, "_FORCED_BACKEND", None)
    backend_val = backend.get() if backend is not None else "auto"

    if backend_val == "cuda":
        if not x.is_cuda or not torch.cuda.is_available():
            _fallback.set_last_dispatch_error("fused_norm_linear", "CUDA unavailable")
            if hasattr(_fallback, "_DISPATCH_STATS") and "cuda_failures" in _fallback._DISPATCH_STATS:
                _fallback._DISPATCH_STATS["cuda_failures"] += 1
            raise RuntimeError("[fused_norm_linear] Backend forced to 'cuda', but CUDA device is unavailable.")
        _fallback.set_last_dispatch_backend("fused_norm_linear", "cuda")
        if hasattr(_fallback, "_DISPATCH_STATS") and "cuda" in _fallback._DISPATCH_STATS:
            _fallback._DISPATCH_STATS["cuda"] += 1
        return _FusedNormLinearFunction.apply(x, weight, bias, eps)

    if backend_val == "triton":
        triton_fn = _get_triton_impl()
        if triton_fn is None or not x.is_cuda:
            _fallback.set_last_dispatch_error("fused_norm_linear", "Triton unavailable or non-CUDA tensor")
            if hasattr(_fallback, "_DISPATCH_STATS") and "triton_failures" in _fallback._DISPATCH_STATS:
                _fallback._DISPATCH_STATS["triton_failures"] += 1
            raise RuntimeError(
                "[fused_norm_linear] Backend forced to 'triton', but Triton implementation is unavailable."
            )
        _fallback.set_last_dispatch_backend("fused_norm_linear", "triton")
        if hasattr(_fallback, "_DISPATCH_STATS") and "triton" in _fallback._DISPATCH_STATS:
            _fallback._DISPATCH_STATS["triton"] += 1
        return triton_fn(x, weight, bias=bias, eps=eps)

    if backend_val == "pytorch" or not x.is_cuda or not torch.cuda.is_available():
        if backend_val == "auto":
            logger.warning(
                "fused_norm_linear is 244x slower than PyTorch reference at the tested shape. "
                "Setting backend='auto' will use PyTorch. To force the custom kernel, use backend='cuda'."
            )
        _fallback.set_last_dispatch_backend("fused_norm_linear", "pytorch")
        if hasattr(_fallback, "_DISPATCH_STATS") and "pytorch" in _fallback._DISPATCH_STATS:
            _fallback._DISPATCH_STATS["pytorch"] += 1
        return fused_norm_linear_pytorch_ref(x, weight, bias=bias, eps=eps)

    if backend_val == "auto":
        logger.warning(
            "fused_norm_linear is 244x slower than PyTorch reference at the tested shape. "
            "Setting backend='auto' will use PyTorch. To force the custom kernel, use backend='cuda'."
        )
    triton_fn = _get_triton_impl()
    if triton_fn is not None:
        try:
            out = triton_fn(x, weight, bias=bias, eps=eps)
            _fallback.set_last_dispatch_backend("fused_norm_linear", "triton")
            if hasattr(_fallback, "_DISPATCH_STATS") and "triton" in _fallback._DISPATCH_STATS:
                _fallback._DISPATCH_STATS["triton"] += 1
            return out
        except (RuntimeError, MemoryError, AssertionError, ValueError) as exc:
            logger.warning("Triton execution failed for fused_norm_linear, falling back to PyTorch", exc_info=True)
            if hasattr(_fallback, "_DISPATCH_STATS") and "triton_failures" in _fallback._DISPATCH_STATS:
                _fallback._DISPATCH_STATS["triton_failures"] += 1

    _fallback.set_last_dispatch_backend("fused_norm_linear", "pytorch")
    if hasattr(_fallback, "_DISPATCH_STATS") and "pytorch" in _fallback._DISPATCH_STATS:
        _fallback._DISPATCH_STATS["pytorch"] += 1
    return fused_norm_linear_pytorch_ref(x, weight, bias=bias, eps=eps)
